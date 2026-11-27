"""Phase and footfall criteria for a single first episode on Go2."""
from dataclasses import dataclass
import math

import numpy as np


H_SWEEP = tuple((h, 1.6) for h in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6))
G_SWEEP = tuple((0.05, g) for g in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4))
H_CONTROL = (0.025, 1.6)
H_REFINED = (0.0125, 1.6)
G_CONTROL = G_SWEEP[0]
PHASE_TARGET = np.array([0.0, 0.5, 0.5, 0.0])  # FL, FR, RL, RR


@dataclass(frozen=True)
class Criteria:
    min_cycles: int = 4
    period_error: float = 0.05
    phase_error: float = 0.05
    cv_max: float = 0.10
    phase_order_min: float = 0.90
    min_readout_fraction: float = 0.95
    contact_threshold_n: float = 1.0
    debounce_s: float = 0.010
    speed_rmse_max: float = 0.20


def circular_difference(a, b):
    return (np.asarray(a) - np.asarray(b) + 0.5) % 1.0 - 0.5


def event_metrics(events, criteria):
    """Use complete FL cycles and match each leg to its expected event."""
    intervals = [np.diff(leg) for leg in events]
    if min(map(len, intervals)) < criteria.min_cycles:
        return {"ok": False, "reason": "insufficient_cycles"}
    period = np.array([np.mean(i) for i in intervals])
    cv = np.array([np.std(i) / p for i, p in zip(intervals, period)])
    phase = [0.0]
    order = [1.0]
    for leg in range(1, 4):
        expected = events[0][:-1] + PHASE_TARGET[leg] * intervals[0]
        inside = (expected >= events[leg][0]) & (expected <= events[leg][-1])
        expected = expected[inside]
        if len(expected) < criteria.min_cycles - 1:
            return {"ok": False, "reason": "insufficient_common_cycles"}
        right = np.searchsorted(events[leg], expected).clip(1, len(events[leg]) - 1)
        left = right - 1
        chosen = np.where(expected - events[leg][left] <= events[leg][right] - expected, left, right)
        if len(np.unique(chosen)) != len(chosen):
            return {"ok": False, "reason": "unmatched_cycles"}
        offset = (events[leg][chosen] - expected) / intervals[0][inside]
        resultant = np.exp(2j * np.pi * offset).mean()
        phase.append(float((PHASE_TARGET[leg] + np.angle(resultant) / (2 * np.pi)) % 1))
        order.append(float(abs(resultant)))
    phase_error = float(np.abs(circular_difference(phase, PHASE_TARGET)).max())
    ok = (np.max(np.abs(period / period[0] - 1)) <= criteria.period_error
          and cv.max() <= criteria.cv_max and min(order) >= criteria.phase_order_min
          and phase_error <= criteria.phase_error)
    return {"ok": bool(ok), "reason": "ok" if ok else "irregular_or_wrong_diagonals",
            "period_s": period.tolist(), "phase_cycles": phase, "cv": cv.tolist(),
            "phase_order": order, "target_phase_error_cycles": phase_error}


def touchdowns(times, force, criteria, dt):
    """Require stable stance and swing to suppress short contact chatter."""
    contact = force > criteria.contact_threshold_n
    edges = np.r_[0, np.flatnonzero(contact[1:] != contact[:-1]) + 1, len(contact)]
    min_samples = max(1, math.ceil(criteria.debounce_s / dt - 1e-9))
    previous = None
    events = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end - start < min_samples:
            continue
        state = bool(contact[start])
        if state and previous is False:
            events.append(times[start])
        previous = state
    return np.array(events)


def phase_wraps(times, angles):
    """Interpolate forward cycle crossings of the sampled phase oscillator."""
    unwrapped = np.unwrap(angles)
    turns = np.floor(unwrapped / (2 * np.pi))
    idx = np.flatnonzero(turns[1:] > turns[:-1])
    fraction = ((turns[idx] + 1) * 2 * np.pi - unwrapped[idx]) / (unwrapped[idx + 1] - unwrapped[idx])
    return times[idx] + fraction * (times[idx + 1] - times[idx])


def evaluate_episode(trace, dt, warmup_s, speed, backend, ending, criteria):
    # trace columns are contact forces [4], body xy velocity [2], CPG phase [4],
    # readout validity, numerical failure, and last A-cell burst times [4].
    times = np.arange(len(trace)) * dt
    window = times >= warmup_s - 1e-10
    times, samples = times[window], trace[window]
    cpg = {"ok": None, "reason": "episode_ended_early"}
    gait = {"ok": False, "reason": "fall"} if ending == "fall" else dict(cpg)
    if trace[:, 11].any():
        cpg = {"ok": False, "reason": "numerical_failure"}
    if ending != "completed":
        return {"cpg": cpg, "gait": gait, "ending": ending}

    if len(samples) < 2:
        unknown = {"ok": None, "reason": "invalid_trace"}
        return {"cpg": cpg if cpg["ok"] is False else unknown, "gait": unknown, "ending": ending}

    if cpg["ok"] is not False and not np.isfinite(samples[:, 6:12]).all():
        cpg = {"ok": None, "reason": "invalid_cpg_trace"}
    elif cpg["ok"] is not False:
        fraction = float(samples[:, 10].mean())
        if fraction < criteria.min_readout_fraction:
            cpg = {"ok": False, "reason": "readout_lost"}
        else:
            if backend == "izh":
                events = [np.unique(x[np.isfinite(x) & (x >= warmup_s) & (x <= times[-1] + dt)])
                          for x in samples[:, 12:16].T]
            else:
                events = [phase_wraps(times, x) for x in samples[:, 6:10].T]
            cpg = event_metrics(events, criteria)
        cpg["readout_fraction"] = fraction

    if not np.isfinite(samples[:, :6]).all():
        gait = {"ok": None, "reason": "invalid_gait_trace"}
    else:
        events = [touchdowns(times, x, criteria, dt) for x in samples[:, :4].T]
        gait = event_metrics(events, criteria)
        error = samples[:, 4:6] - np.array([speed, 0])
        gait["speed_rmse_m_s"] = float(np.sqrt(np.square(error).sum(axis=1).mean()))
        if gait["ok"] and gait["speed_rmse_m_s"] > criteria.speed_rmse_max:
            gait.update(ok=False, reason="speed_tracking")
    return {"cpg": cpg, "gait": gait, "ending": ending}


def relative_verdict(candidate, reference, criteria):
    if reference["ok"] is not True:
        return None, "reference_" + reference["reason"]
    if candidate["ok"] is not True:
        return candidate["ok"], candidate["reason"]
    period_error = np.max(np.abs(np.asarray(candidate["period_s"]) / reference["period_s"] - 1))
    phase_error = np.max(np.abs(circular_difference(candidate["phase_cycles"], reference["phase_cycles"])))
    if period_error > criteria.period_error:
        return False, "period_changed"
    if phase_error > criteria.phase_error:
        return False, "phase_changed"
    return True, "preserved"


def slice_verdict(series, run, refinement, control, control_refinement, criteria):
    result = {}
    for name in ("cpg", "gait"):
        reference_ok, _ = relative_verdict(control[name], control_refinement[name], criteria)
        if reference_ok is not True:
            value, reason = None, "reference_unresolved"
        else:
            value, reason = relative_verdict(run[name], control[name], criteria)
            if series == "g":
                fine_value, _ = relative_verdict(refinement[name], control[name], criteria)
                if value != fine_value or value is None:
                    value, reason = None, "integration_refinement_unresolved"
                elif value and relative_verdict(run[name], refinement[name], criteria)[0] is not True:
                    value, reason = None, "integration_refinement_unresolved"
        result[name] = value
        result[name + "_reason"] = reason
    values = [result["cpg"], result["gait"]]
    result["joint"] = False if False in values else None if None in values else True
    return result


def summarize(values, target=0.95):
    passed = sum(v is True for v in values)
    failed = sum(v is False for v in values)
    unknown = len(values) - passed - failed
    needed = math.ceil(target * len(values))
    verdict = True if passed >= needed else False if passed + unknown < needed else None
    return {"preserved": verdict, "passed": passed, "failed": failed,
            "unknown": unknown, "observed_fraction": passed / len(values)}
