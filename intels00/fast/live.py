"""One causal Go2 CPG frame per Isaac callback. No precomputed actions or replay."""
from functools import partial
import weakref

import torch

from ._launcher import launch
from .precompute_cpg import FRAME_S, _check, _packed, _times


def _buffers(cpg, core):
    n = cpg.num_envs
    # The current tensor is replaced by set_omega on each new policy action.
    values = (core.v, core.u, core.syn, core.spike_trace, core.current,
              cpg._r, cpg._r_dot, cpg._r_ddot, cpg._mu, core.time_ms,
              core.last_spike_ms, core.last_onset_ms, core.period_ms, core.spike_count, core.burst_count)
    shapes = ((n, 8),) * 4 + ((n, 4),) + ((n, 4, 2),) * 4 + (
        (n,), (n, 8), (n, 4), (n, 4), (n, 8), (n, 4))
    types = (torch.float32,) * 9 + (torch.float64,) * 4 + (torch.int64,) * 2
    for v, shape, dtype in zip(values, shapes, types, strict=True):
        if (v.shape != shape or v.dtype != dtype or not v.is_contiguous()
                or v.device != core.v.device or v.requires_grad):
            raise ValueError(f"Bad live CPG buffer, expected contiguous {dtype} {shape} on {core.v.device}")
    return values


@torch.no_grad()
def _advance(cpg, engine, weights, table, ticks, duration_s):
    core, clock = cpg._izh, cpg.clock
    if clock._duration_ticks(duration_s, "physics_dt") != ticks:
        raise ValueError("Live CPG requires one 5 ms physics tick")
    if torch.is_autocast_enabled(core.v.device.type) or weights.device != core.v.device:
        raise ValueError("Live CPG requires the original device and float32 without autocast")
    launch(engine, (cpg.num_envs, 100, 2), (weights, table, *_buffers(cpg, core)), symbol="izh_step")
    finite = torch.isfinite(core.v).all(1) & torch.isfinite(core.u).all(1) & torch.isfinite(core.syn).all(1)
    core.numerical_failure.logical_or_(~finite)
    if bool(core.numerical_failure.any()):
        raise FloatingPointError("Nonfinite state or delivery overflow in live Izh controller")
    # Same native readout as MultiClockCPG. The last delivery is at the
    # frame boundary, so each environment's pending queue remains empty.
    cpg._theta, cpg._theta_dot, cpg.phase_valid = core.phase_readout()
    clock.ticks.add_(ticks)
    clock.integration_count.add_(100)
    clock.delivery_count.add_(50)


@torch.no_grad()
def enable_live(cpg, engine="cuda"):
    """Install on a freshly reset, aligned controller only. Keep the native reset."""
    if "advance" in vars(cpg):
        raise ValueError("This CPG already has an advance override")
    n, _, h, g, tick, _ = _check(cpg, 1, engine)
    if (h * 100, g * 50) != (tick, tick):
        raise ValueError("Live Go2 requires h=0.05 ms, g=0.1 ms, physics=5 ms")
    core = cpg._izh
    device = core.v.device
    _buffers(cpg, core)
    if (core.weights.shape != (8, 8) or core.weights.dtype != torch.float32
            or core.weights.device != device or not bool(torch.isfinite(core.weights).all())):
        raise ValueError("Unexpected Izh weights")
    weights = _packed(core.weights, n, 8)
    row = _times(h, h, cpg.clock.quantum_s, device)[1]
    trace = torch.exp(-row[1:2].float() / 30.).double()
    table = torch.cat((row, trace, row.new_tensor([8.])))
    cpg.advance = partial(_advance, weakref.proxy(cpg), engine, weights, table, tick)


def _signals(cpg):
    core = cpg._izh
    return (*_buffers(cpg, core), cpg._theta, cpg._theta_dot, cpg.phase_valid,
            cpg._pending_spikes, core.numerical_failure, cpg.clock.ticks,
            cpg.clock.integration_count, cpg.clock.delivery_count)


@torch.no_grad()
def verify_live(cpg, engine="cuda"):
    """Exercise the actual batch/device and clock settings without stepping the robot."""
    from modules.drive_probe import current_to_policy_action
    from modules.multiclock_cpg import MultiClockCPG

    n = cpg.num_envs
    device = cpg._r.device
    opts = dict(device=device, num_envs=n, config=cpg.cfg, h_s=cpg.h_s, g_s=cpg.g_s,
                backend="izh", topology=cpg.topology, coupling_strength=cpg.coupling_strength,
                izh_config=cpg._izh.cfg)
    if not cpg.cfg.use_fixed_initialization:
        raise ValueError("The live training check expects fixed Go2 initialization")
    # Do not consume the real controller's RNG or change the training seed.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        native, fast = MultiClockCPG(**opts), MultiClockCPG(**opts)
        ids = torch.arange(n, device=device)
        native.reset(ids)
        fast.reset(ids)
        enable_live(fast, engine)
        drive = current_to_policy_action(5., current_gain=native._izh.cfg.current_gain,
                                         omega_range=cpg.cfg.omega_range, action_scale=.5)
        actions = torch.full((n, 12), float(drive), device=device)
        pattern = torch.arange(n * 8, device=device).view(n, 8)
        bad = torch.zeros(len(_signals(native)), dtype=torch.bool, device=device)
        seen = torch.zeros(n, dtype=torch.bool, device=device)
        for frame in range(160):
            if frame == 128:
                native.reset(ids[::3])
                fast.reset(ids[::3])
            if frame % 4 == 0:
                actions[:, :8] = (pattern + 3 * frame).remainder(23).float() / 11. - 1.
                native.latch_actions(actions * .5)
                fast.latch_actions(actions * .5)
            native.advance(FRAME_S)
            fast.advance(FRAME_S)
            seen.logical_or_(fast.valid)
            flags = []
            for a, b in zip(_signals(native), _signals(fast), strict=True):
                same = a == b
                if a is native._izh.period_ms:
                    same |= torch.isnan(a) & torch.isnan(b)
                flags.append(~same.all())
            bad.logical_or_(torch.stack(flags))
            if (frame + 1) % 40 == 0:
                if bool(bad.any()):
                    raise RuntimeError(f"Live CPG mismatch by frame {frame + 1}, fields {bad.nonzero().flatten().tolist()}")
                print(f"[INTELS] Live CPG vs PyTorch {frame+1}/160", flush=True)
        if not bool(seen.any()):
            raise RuntimeError("The live equivalence test never observed a valid rhythm")
        torch.testing.assert_close(native.foot_positions(), fast.foot_positions(), rtol=0, atol=0)
    print(f"[INTELS] PASS live CPG ({engine}, {n} environments, variable actions and partial reset)", flush=True)
