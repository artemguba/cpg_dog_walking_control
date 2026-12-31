"""Article-style burst rhythm independent of the robot's target diagonals."""
import numpy as np

from .rhythm import pattern


def burst_score(onsets_s, failed, warmup, end_s, criteria):
    if failed:
        return {"ok": False, "reason": "numerical_failure"}
    events = []
    for x in onsets_s.T:
        # The first burst overlapping the window may be incomplete.
        times = np.unique(x[np.isfinite(x) & (x >= warmup) & (x < end_s)])
        events.append(times[1:])
    return {**pattern(events, criteria), "onsets_used": [len(x) for x in events]}
