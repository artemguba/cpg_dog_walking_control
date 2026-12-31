"""Pattern-independent rhythm scoring for four event streams."""
from __future__ import annotations

import math

import numpy as np


def pattern(events, criteria):
    """Measure a rhythm without imposing a gait or common period.

    Input is four ordered arrays of event times (seconds) in the analysis
    window. Only full inter-event intervals count toward min_cycles. At each
    event of channel 0, interpolate the cycle number of channel j, using only
    times bracketed by j. Positive phase means a lead, so a quarter-cycle
    delay appears as 0.75. Circular comparison against another trajectory
    belongs to the caller, independently of this within-trajectory check.
    """
    series = [np.asarray(times, dtype=np.float64) for times in events]
    if len(series) != 4 or any(t.ndim != 1 for t in series):
        raise ValueError("Expected four one-dimensional event time arrays")
    if criteria.min_cycles < 1:
        raise ValueError("min_cycles must be positive")
    intervals = [np.diff(t) for t in series]
    if any(not np.isfinite(t).all() for t in series) or any(np.any(dt <= 0) for dt in intervals):
        return {"ok": None, "reason": "invalid_events"}
    if min(map(len, intervals)) < criteria.min_cycles:
        return {"ok": False, "reason": "insufficient_cycles"}

    periods = [float(np.median(dt)) for dt in intervals]
    cv = [float(np.std(dt, ddof=0) / np.mean(dt)) for dt in intervals]
    phases, orders = [0.0], [1.0]
    reference = series[0]
    for t in series[1:]:
        inside = reference[(reference >= t[0]) & (reference <= t[-1])]
        if len(inside) < criteria.min_cycles:
            return {"ok": False, "reason": "insufficient_common_cycles"}
        cycles = np.interp(inside, t, np.arange(t.size, dtype=np.float64))
        # The reference cycle index is integral at every sampling event.
        vector = np.exp(1j * math.tau * np.remainder(cycles, 1.0)).mean()
        phase = float(np.angle(vector) / math.tau) % 1.0
        phases.append(0.0 if phase == 1.0 else phase)
        orders.append(min(1.0, float(abs(vector))))

    reason = "ok"
    if max(cv) > criteria.cv_max:
        reason = "irregular_period"
    elif min(orders) < criteria.phase_order_min:
        reason = "phase_unlocked"
    return {"ok": reason == "ok", "reason": reason, "period_s": periods,
            "phase_cycles": phases, "cv": cv, "phase_order": orders}
