"""Precompute every 5 ms boundary for a freshly reset, open-loop Izh CPG.

This module does not import Isaac. Precompute does not mutate the controller.
Frame k gives the state AFTER advance(k), needed for the following command.
"""
from dataclasses import dataclass, fields
from functools import lru_cache
import math

import torch

from modules.izh_neurons import IzhConfig
from ._launcher import launch, warmup

FRAME_S = .005


@dataclass(frozen=True)
class Plan:
    r: torch.Tensor
    r_dot: torch.Tensor
    r_ddot: torch.Tensor
    theta: torch.Tensor
    theta_dot: torch.Tensor
    phase_valid: torch.Tensor
    last_onset_ms: torch.Tensor
    period_ms: torch.Tensor
    numerical_failure: torch.Tensor
    integration_count: torch.Tensor
    delivery_count: torch.Tensor


def _check(cpg, frames, engine):
    core, clock = cpg._izh, cpg.clock
    if not isinstance(frames, int) or not 1 <= frames < 2**31 or not 1 <= cpg.num_envs < 2**28:
        raise ValueError("Invalid frame or batch count")
    if cpg.backend != "izh" or core is None or core.dtype != torch.float32:
        raise ValueError("Only float32 Izh controllers are supported")
    if {"cpu": "cpp", "cuda": "cuda"}.get(core.v.device.type) != engine or engine not in ("cpp", "cuda"):
        raise ValueError("Use engine cpp for CPU or cuda for CUDA")
    defaults = IzhConfig()
    for f in fields(defaults):
        if f.name not in ("topology", "coupling_strength", "seed", "mutual_inhibition", "current_gain"):
            if getattr(core.cfg, f.name) != getattr(defaults, f.name):
                raise ValueError("Unsupported Izh setting: " + f.name)
    if cpg.cfg.convergence_factor != 150 or tuple(cpg.cfg.mu_range) != (1., 2.):
        raise ValueError("The fixed amplitude filter must match the Go2 defaults")
    if any(bool(t.any()) for t in (clock.ticks, clock.integration_count, clock.delivery_count,
                                   core.time_ms, cpg._pending_spikes, core.syn, core.numerical_failure,
                                   core.spike_count, core.burst_count)):
        raise ValueError("Precompute only supports a newly reset CPG")
    if not (torch.isneginf(core.last_spike_ms).all() and torch.isneginf(core.last_onset_ms).all()
            and torch.isnan(core.period_ms).all()):
        raise ValueError("Initial burst history is not empty")
    h, g = clock.h_ticks, clock.g_ticks
    tick = clock._duration_ticks(FRAME_S, "frame")
    unit = math.gcd(h, g, tick)
    if h // unit > 65536 or frames*tick + max(h, g) >= 2**62:
        raise ValueError("Clock exceeds kernel bounds")
    return cpg.num_envs, frames, h, g, tick, unit


def _times(h, unit, quantum, device):
    # Match the order of cast and multiplication on the original device.
    sec = torch.arange(h // unit + 1, device=device, dtype=torch.int64).mul_(unit).double() * quantum
    ms = sec * 1000.
    dt = ms.float()
    return torch.stack((sec, ms, torch.exp(-dt/40.).double(), torch.exp(-dt/20.).double()), 1).contiguous()


@lru_cache(maxsize=16)
def _jumps(raw, n, device, stream_id, precision, tf32, base):
    # All real weight rows select <=1 of the two neurons from each leg.
    # Reuse the backend's [n,8] @ [8,8] rounding for base**4 input patterns.
    import numpy as np
    w = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(8, 8).copy()).to(device)
    if bool(((w.view(8, 4, 2) != 0).sum(-1) > 1).any()):
        raise ValueError("Unsupported dense connections inside a leg")
    size = base**4
    padded = ((size + n - 1) // n) * n
    index = torch.arange(padded, device=device)[:, None]
    powers = torch.tensor([1, base, base**2, base**3], device=device)
    digits = torch.div(index, powers, rounding_mode="floor") % base
    inputs = digits.float().repeat_interleave(2, 1).contiguous()
    table = torch.empty_like(inputs)
    for chunk, result in zip(inputs.split(n), table.split(n)):
        torch.mm(chunk, w.T, out=result)
    table = table[:size]
    return torch.cat([w, table]).contiguous()


def _packed(w, n, base):
    device = w.device
    cuda = device.type == "cuda"
    stream_id = torch.cuda.current_stream(device).cuda_stream if cuda else 0
    return _jumps(w.cpu().numpy().tobytes(), n, device, stream_id, torch.get_float32_matmul_precision(),
                  torch.backends.cuda.matmul.allow_tf32 if cuda else False, base)


@torch.inference_mode()
def precompute(cpg, frames, engine):
    sizes = _check(cpg, frames, engine)
    n, _, h, g, tick, unit = sizes
    core = cpg._izh
    device = core.v.device
    x = torch.cat([a.reshape(n, -1) for a in (core.v, core.u, core.current,
                                               cpg._r, cpg._r_dot, cpg._mu)], 1).contiguous()
    w = core.weights.contiguous()
    for t, shape in ((x, (n, 44)), (w, (8, 8))):
        if (t.shape != shape or t.dtype != torch.float32 or t.device != device
                or not torch.isfinite(t).all()):
            raise ValueError("Invalid initial state, weights or current")
    if torch.is_autocast_enabled(device.type):
        raise ValueError("Autocast is not supported for strict CPG replay")
    table = _times(h, unit, cpg.clock.quantum_s, device)
    states = x.new_empty((frames, n, 32))
    events = table.new_empty((frames, n, 10))
    counts = torch.empty((frames, n, 2), dtype=torch.int64, device=device)
    # Coarse integration can produce a spike on nearly every endpoint.
    # Retry from the original immutable state if a short code overflows.
    for base in (8, 20):
        table[0, 0] = base
        packed = _packed(w, n, base)
        launch(engine, sizes, (x, packed, table, states, events, counts))
        flags = events[:, :, 8].long()
        if not bool(((flags < 0) | (flags > 15)).any()):
            break
    else:
        raise RuntimeError("Spike count exceeds the compiled lookup table. Use native engine.")
    valid = (flags.unsqueeze(-1) & flags.new_tensor([1, 2, 4, 8])).bool()
    bits = events[:, :, 9].bool()
    # Endpoint count against the exact union of h, g and frame grids.
    end = frames * tick
    steps = (end//h + end//g + frames - end//math.lcm(h, g) - end//math.lcm(h, tick)
             - end//math.lcm(g, tick) + end//math.lcm(h, g, tick))
    if bool((counts[-1] != counts.new_tensor([steps, end//g])).any()):
        raise RuntimeError("Precomputed clocks differ from the requested schedule")
    r, dr, ddr = states[:, :, :24].view(frames, n, 3, 4, 2).unbind(2)
    return Plan(r, dr, ddr, states[:, :, 24:28], states[:, :, 28:32], valid,
                events[:, :, :4], events[:, :, 4:8], bits, counts[:, :, 0], counts[:, :, 1])

