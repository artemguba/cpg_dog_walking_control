import json

import numpy as np
import pytest

from intels00.rhythm import pattern
from modules.hg_eval import Criteria, circular_difference


def test_synchronous_channels_do_not_need_a_trot():
    t = np.arange(7) * 0.25
    out = pattern([t] * 4, Criteria(min_cycles=6))
    assert out["ok"] is True
    assert out["period_s"] == [0.25] * 4
    assert out["phase_cycles"] == [0.] * 4
    assert out["phase_order"] == [1.] * 4
    json.dumps(out, allow_nan=False)


def test_quarter_cycle_delay_and_invariance_to_common_time_shift():
    t = np.arange(10.)
    events = [t, t + .25, t + .5, t + .75]
    out = pattern(events, Criteria())
    assert out["ok"] is True
    np.testing.assert_allclose(out["phase_cycles"], [0, .75, .5, .25])
    assert pattern([x + 25 for x in events], Criteria()) == out


def test_circular_average_at_zero_wrap():
    t = np.arange(1., 11.)
    shifted = np.arange(12.) + np.tile([-.02, .02], 6)
    out = pattern([t, shifted, t, t], Criteria())
    assert out["ok"] is True
    assert abs(circular_difference(out["phase_cycles"][1], 0)) < 1e-12
    assert out["phase_order"][1] == pytest.approx(np.cos(2 * np.pi * .02 / 1.04))


def test_locked_double_rate_not_disqualified_by_different_period():
    t = np.arange(8.)
    other = np.arange(15) * 0.5
    out = pattern([t, t, other, t], Criteria())
    assert out["ok"] is True
    assert out["period_s"] == [1., 1., .5, 1.]


def test_irregular_period_uses_median_for_period_but_mean_for_cv():
    intervals = np.array([1., 1., 1., 1., 2.])
    t = np.r_[0., intervals.cumsum()]
    out = pattern([t] * 4, Criteria())
    assert out["ok"] is False
    assert out["reason"] == "irregular_period"
    assert out["period_s"][0] == 1.
    assert out["cv"][0] == pytest.approx(np.std(intervals) / np.mean(intervals))
    assert out["phase_order"][0] == 1.


def test_phase_drift_with_regular_individual_periods():
    t = np.arange(20.)
    out = pattern([t, t * 1.1, t, t], Criteria())
    assert out["ok"] is False
    assert out["reason"] == "phase_unlocked"
    assert max(out["cv"]) < 1e-12
    assert out["phase_order"][1] < .9


def test_no_extrapolation_and_minimum_full_cycles():
    t = np.arange(7.)
    cfg = Criteria(min_cycles=6)
    assert pattern([t, t[:-1], t, t], cfg)["reason"] == "insufficient_cycles"
    assert pattern([t, [], t, t], cfg)["reason"] == "insufficient_cycles"
    assert pattern([t, t + 5, t, t], cfg)["reason"] == "insufficient_common_cycles"


@pytest.mark.parametrize("event", [np.nan, np.inf, 3., 1.])
def test_bad_event_times_are_unresolved(event):
    t = np.arange(8.)
    bad = t.copy()
    bad[4] = event
    assert pattern([t, t, t, bad], Criteria()) == {"ok": None, "reason": "invalid_events"}
