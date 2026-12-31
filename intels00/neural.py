"""Neural-only INTELS arm, using the repository's original Izh dynamics.

One batch, no episode resets or policy feedback. Sample immediately BEFORE each
5 ms interval, as in scripts.run_go2_hg_sweep.record_rollout. These boundaries
split numerical steps even for constant input. No robot or contact is simulated.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from modules.drive_probe import current_to_policy_action
from modules.hg_eval import Criteria, event_metrics
from modules.izh_neurons import IzhConfig
from modules.multiclock_cpg import MultiClockCPG

from .protocol import controller_options, finish_clock
from .events import burst_score

FRAME_S = 0.005


def _schedule(h, g, frame, end):
    """Union of absolute integer grids, no rounding of g/h or frame/h."""
    now = 0
    while now < end:
        stop = min((now // d + 1) * d for d in (h, g, frame))
        yield stop - now, stop % g == 0, stop % frame == 0
        now = stop


def _synchronous(cpg, frame, end, hist):
    """Advance the synchronous batch with no idle calls. Yield once per frame.

    Only the original neural state and spike queue feed the neural process.
    The amplitude filter and phase readout never feed back into these states.
    Accordingly the former is omitted and the latter is evaluated at sampling
    times only. No intermediate motor commands are computed in this arm.
    """
    clock, core = cpg.clock, cpg._izh
    pending = cpg._pending_spikes
    duration = {}
    deliveries = 0
    for ticks, due, at_frame in _schedule(clock.h_ticks, clock.g_ticks, frame, end):
        if ticks not in duration:
            # Match NeuralClock.advance -> MultiClockCPG._integrate, including
            # operation order and float64 timekeeping for event timestamps.
            raw = torch.full((cpg.num_envs,), ticks, device=core.device, dtype=torch.float64)
            duration[ticks] = raw * clock.quantum_s * 1000.0
        hist[ticks] += 1
        pending.add_(core.integrate(duration[ticks]))
        if due:
            core.deliver(pending)
            pending.zero_()
            deliveries += 1
        if at_frame:
            yield
    clock.ticks.fill_(end)
    clock.integration_count.fill_(sum(hist.values()))
    clock.delivery_count.fill_(deliveries)


def _reference(cpg, frame, end, hist):
    """Original full controller, including idle callbacks and amplitude filter."""
    clock = cpg.clock
    hist.update(step for step, _, _ in _schedule(clock.h_ticks, clock.g_ticks, frame, end))
    for _ in range(end // frame):
        cpg.advance(FRAME_S)
        yield


def _score(times, onsets_ms, valid, failed, warmup, criteria):
    """Use the same burst and phase criteria as the Go2 arm, without gait data."""
    window = times >= warmup - 1e-10
    if failed:
        return {"ok": False, "reason": "numerical_failure"}
    if window.sum() < 2:
        return {"ok": None, "reason": "invalid_trace"}
    fraction = float(valid[window].mean())
    if fraction < criteria.min_readout_fraction:
        result = {"ok": False, "reason": "readout_lost"}
    else:
        # Distinct A-cell onsets are >= 40 ms apart. Sampling every 5 ms
        # therefore cannot skip two onsets in one frame. A -inf before the
        # first burst is a sentinel; it is not an event at t=0.
        events = []
        for column in onsets_ms[window].T:
            t = np.unique(column[np.isfinite(column)]) * 0.001
            events.append(t[(t >= warmup) & (t <= times[-1] + FRAME_S)])
        result = event_metrics(events, criteria)
        result["onsets_in_window"] = [len(t) for t in events]
    result["readout_fraction"] = fraction
    return result


@torch.inference_mode()
def run_neural(job):
    """Evaluate one fixed-current (h,g) cell, h and g in ms, horizon in s.

    The initial voltages are exactly the first draw of IzhNeuralCore with this
    seed. Environment indices can be paired across cells on the same device.
    Pass scheduler='reference' to check the default 'sync' implementation.
    """
    scheduler = job.get("scheduler", "sync")
    if scheduler not in ("sync", "reference"):
        raise ValueError("scheduler must be sync or reference")
    n, device = job["num_envs"], job["device"]
    h_ms, g_ms = job["pair_ms"]
    criteria = Criteria(**job["criteria"])
    warmup, seconds = float(job["warmup"]), float(job["seconds"])
    if not 0 <= warmup < seconds or not math.isfinite(seconds):
        raise ValueError("require 0 <= warmup < seconds, both finite")
    cpg = MultiClockCPG(
        device=device, num_envs=n, backend="izh", topology=job["topology"],
        **controller_options((h_ms, g_ms)), dt=FRAME_S,
        coupling_strength=job["gain"], izh_config=IzhConfig(seed=job["seed"]),
    )
    finish_clock(cpg, job["pair_ms"])
    clock, core = cpg.clock, cpg._izh
    frame = clock._duration_ticks(FRAME_S, "frame")
    end = clock._duration_ticks(seconds, "seconds")
    frames, remainder = divmod(end, frame)
    if remainder:
        raise ValueError("seconds must be a multiple of the 5 ms sampling period")
    if core.cfg.burst_gap_ms <= FRAME_S * 1000:
        raise ValueError("Sampling must be faster than the minimum burst gap")
    # IzhNeuralCore already initialized the batch. Do not draw another V0 on
    # reset. The original controller mapping keeps current in its native units.
    actions = torch.zeros((n, 12), dtype=torch.float32, device=device)
    actions[:, 8:] = current_to_policy_action(
        job["current"], current_gain=core.cfg.current_gain,
        omega_range=cpg.cfg.omega_range, action_scale=1.0,
    )
    cpg.latch_actions(actions)
    initial_v, initial_u = core.v.clone(), core.u.clone()
    theta = torch.empty((frames, n, 4), dtype=torch.float32, device=device)
    onsets = torch.empty_like(theta, dtype=torch.float64)
    valid = torch.empty_like(theta, dtype=torch.bool)
    failed = torch.empty((frames, n), dtype=torch.bool, device=device)
    hist = Counter()
    advance = _synchronous if scheduler == "sync" else _reference
    intervals = advance(cpg, frame, end, hist)
    for i in range(frames):
        angle, _, usable = core.phase_readout()
        theta[i] = angle
        valid[i] = usable
        failed[i] = core.numerical_failure
        onsets[i] = core.last_onset_ms
        next(intervals)
    if next(intervals, False) is not False:
        raise RuntimeError("Neural schedule produced extra frames")
    if not (torch.all(clock.ticks == end)
            and torch.all(clock.delivery_count == end // clock.g_ticks)
            and torch.all(clock.integration_count == sum(hist.values()))
            and sum(dt * count for dt, count in hist.items()) == end):
        raise RuntimeError("Neural clock, deliveries and integration grid disagree")

    times = np.arange(frames, dtype=np.float64) * FRAME_S
    raw = {
        "time_s": times, "theta": theta.cpu().numpy(),
        "last_onset_ms": onsets.cpu().numpy(), "phase_valid": valid.cpu().numpy(),
        "valid": valid.all(dim=2).cpu().numpy(), "numerical_failure": failed.cpu().numpy(),
        "initial_v": initial_v.cpu().numpy(), "initial_u": initial_u.cpu().numpy(),
        "spike_count": core.spike_count.cpu().numpy(), "burst_count": core.burst_count.cpu().numpy(),
        "final_failure": core.numerical_failure.cpu().numpy(),
        "pending_spikes": cpg._pending_spikes.cpu().numpy(),
        "current": core.current.cpu().numpy(),
    }
    if job["save_traces"]:
        folder = Path(job["folder"])
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "trace.npz", **raw)

    episodes = []
    for i in range(n):
        score = _score(times, raw["last_onset_ms"][:, i], raw["valid"][:, i],
                       raw["final_failure"][i], warmup, criteria)
        rhythm = burst_score(raw["last_onset_ms"][:, i] * .001, raw["final_failure"][i],
                             warmup, seconds, criteria)
        episodes.append({"rhythm": rhythm, "cpg": score, "gait": {"ok": None, "reason": "not_simulated"},
                         "ending": "completed"})
    diagnostics = {
        "scope": "neural_only", "scheduler": scheduler, "dtype": str(core.dtype),
        "sample_period_s": FRAME_S, "frames": frames, "duration_s": seconds,
        "clock_quantum_s": clock.quantum_s, "substep_histogram_ticks": {str(k): v for k, v in sorted(hist.items())},
        "integration_steps": sum(hist.values()), "deliveries": end // clock.g_ticks,
        "max_clock_error_ms": float((core.time_ms - seconds * 1000).abs().max()),
        "current_actual": float(raw["current"][0, 0]),
        "numerical_failures": int(raw["final_failure"].sum()),
        "initial_state_sha256": hashlib.sha256(
            raw["initial_v"].tobytes() + raw["initial_u"].tobytes()
        ).hexdigest(),
    }
    return {"episodes": episodes, "diagnostics": diagnostics}
