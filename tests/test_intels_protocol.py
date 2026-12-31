"""Regression tests for the ID 00 grid, reference protocol and event comparisons."""

from types import SimpleNamespace

import pytest

from intels00 import protocol as p
from intels00.maps import cp_lower, policies
from modules.hg_eval import Criteria
from modules.multiclock_cpg import MultiClockCPG


# Axes in ms transcribed independently from the SpikingNN panel on page 2.
H = (.0125, .025, .05, .1, .2, .4, .8, 1.6, 3.2)
G = (.025, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4, 12.8)


def _spec():
    return p.build_spec(SimpleNamespace(
        profile="full", num_envs=None, seconds=None, warmup=None, seed=50001, topologies=None,
        gain=.1, current=5., speed=.4, amplitude=.5, mode="neural", checkpoint=None, scheduler="sync",
        device=None, no_traces=False, refinements=3,
    ))


def _metric(phase=0., period=1.):
    return dict(ok=True, reason="ok", period_s=[1., 1., 1., period], phase_cycles=[0., .5, .5, phase])


def _episode():
    return {"cpg": _metric(), "gait": _metric()}


def _level():
    return [_episode() for _ in range(4)]


def test_full_matches_spiking_grid_without_repeated_or_unplanned_pairs():
    spec = _spec()
    planned = {(h, g) for h in H for g in G if g >= h}
    assert len(planned) == len(spec["grid"]) == 62
    assert {tuple(xy) for xy in spec["grid"]} == planned
    assert all((g / h).is_integer() for h, g in planned)
    assert spec["num_envs"] == 256
    assert spec["ref_period"] == spec["ref_phase"] == .005
    assert spec["criteria"]["period_error"] == spec["criteria"]["phase_error"] == .05
    assert spec["criteria"]["cv_max"] == .1
    assert spec["criteria"]["phase_order_min"] == .9
    assert {tuple(x) for x in p.grid("smoke")} <= planned
    assert {tuple(x) for x in p.grid("pilot")} <= planned


def test_four_corners_and_three_joint_halvings_reuse_only_identical_runs():
    spec = _spec()
    initial = [[.003125, .00625], [.00625, .00625], [.003125, .0125], [.00625, .0125]]
    assert len(spec["corners"]) == 4
    for level, group in enumerate(spec["corners"]):
        assert group == [[h / 2**level, g / 2**level] for h, g in initial]
        if level:
            assert group[-1] == spec["corners"][level - 1][0]
    jobs = p.pairs(spec)
    assert len(jobs) == 62 + 4 + 3 * 3
    assert len({p.key("ring", xy) for xy in jobs}) == len(jobs)
    assert {tuple(x) for x in jobs} == {tuple(x) for block in [spec["grid"], *spec["corners"]] for x in block}


@pytest.mark.parametrize("pair", p.pairs({"grid": [], "corners": p.corners("full", 3)}))
def test_controller_clock_preserves_every_corner_including_fractional_nanoseconds(pair):
    cpg = MultiClockCPG(num_envs=2, backend="izh", device="cpu", **p.controller_options(pair))
    p.finish_clock(cpg, pair)
    h_s, g_s = (ms * .001 for ms in pair)
    assert cpg.h_s == pytest.approx(h_s, abs=1e-18)
    assert cpg.g_s == pytest.approx(g_s, abs=1e-18)
    clock = cpg.clock
    assert clock.h_ticks * clock.quantum_s == pytest.approx(h_s, abs=1e-18)
    assert clock.g_ticks * clock.quantum_s == pytest.approx(g_s, abs=1e-18)
    # The finest h is 390.625 ns. Rounding to 391 ns would shift delivery times.
    cpg.advance(2 * g_s)
    assert clock.ticks.tolist() == [2 * clock.g_ticks] * 2
    assert clock.delivery_count.tolist() == [2, 2]
    assert clock.integration_count.tolist() == [2 * round(g_s / h_s)] * 2
    assert cpg._izh.time_ms.tolist() == pytest.approx([2 * pair[1]] * 2, abs=1e-14)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("ok", [None, False])
def test_every_corner_is_required_and_an_unresolved_reference_cannot_pass(index, ok):
    group = _level()
    group[index]["cpg"] = {"ok": ok, "reason": "unavailable" if ok is None else "irregular"}
    spec = _spec()
    refs = {metric: p.resolve([group], metric, spec) for metric in ("cpg", "gait")}
    assert refs["cpg"][:2] == (None, None)
    assert refs["gait"][0] == 0
    outcome = p.paired_outcome(_episode(), refs, Criteria(**spec["criteria"]))
    assert outcome["cpg"]["ok"] is None
    assert outcome["cpg"]["reason"] == "unresolved_reference"
    assert outcome["gait"]["ok"] is True
    assert outcome["joint"]["ok"] is None


@pytest.mark.parametrize("size", [0, 1, 2, 3])
def test_incomplete_group_never_counts_as_resolved(size):
    try:
        level, ref, _ = p.resolve([_level()[:size]], "cpg", _spec())
    except ValueError:
        return
    assert level is None and ref is None


def test_first_passing_refinement_per_metric_and_history():
    levels = [_level() for _ in range(4)]
    levels[0][1]["cpg"] = _metric(phase=.00501)
    levels[1][2]["cpg"] = _metric(period=1.00501)
    levels[2][3]["cpg"] = {"ok": None, "reason": "invalid_events"}
    spec = _spec()
    refs = {metric: p.resolve(levels, metric, spec) for metric in ("cpg", "gait")}
    level, anchor, history = refs["cpg"]
    assert level == 3 and anchor == levels[3][0]["cpg"]
    assert [len(block) for block in history] == [3, 3, 3, 3]
    assert [history[i][i]["ok"] for i in range(3)] == [False, False, None]
    assert refs["gait"][0] == 0 and len(refs["gait"][2]) == 1
    assert p.resolve(levels[:3], "cpg", spec)[:2] == (None, None)
    outcome = p.paired_outcome(_episode(), refs, Criteria())
    assert outcome["cpg"]["refinement"] == 3
    assert outcome["gait"]["refinement"] == 0
    assert outcome["joint"]["ok"] is True


@pytest.mark.parametrize("phase,period,accepted", [
    (.005, 1., True), (.995, 1., True), (.00500001, 1., False),
    (0., .995, True), (0., 1.005, True), (0., .99499999, False),
])
def test_reference_phase_and_period_tolerances_are_inclusive(phase, period, accepted):
    group = _level()
    group[3]["gait"] = _metric(phase, period)
    level, ref, _ = p.resolve([group], "gait", _spec())
    assert (level == 0) is accepted
    assert (ref is not None) is accepted


@pytest.mark.parametrize("phase,origin,period,accepted", [
    (.02, .99, 1., True), (.99, .02, 1., True),
    (.05, 0., 1., True), (.95, 0., 1., True),
    (.05000001, 0., 1., False), (.94999999, 0., 1., False),
    (0., 0., 1.05, True), (0., 0., .95, True), (0., 0., 1.05000001, False),
])
def test_relative_phase_wraparound_and_inclusive_episode_tolerances(phase, origin, period, accepted):
    outcome = p.compare(_metric(phase, period), _metric(phase=origin), Criteria())
    assert outcome["ok"] is accepted
    assert outcome["phase_error"] == pytest.approx(min(abs(phase - origin), 1 - abs(phase - origin)))
    assert outcome["period_error"] == pytest.approx(abs(period - 1))


def test_false_joint_requires_a_known_failure_not_two_unknowns():
    refs = {"cpg": (None, None, []), "gait": (0, _metric(), [])}
    episode = _episode()
    for ok in (None, False):
        episode["gait"] = {"ok": ok, "reason": "not_simulated" if ok is None else "fall"}
        result = p.paired_outcome(episode, refs, Criteria())
        assert result["joint"]["ok"] is ok


def test_manually_transcribed_spikingnn_map_recovers_page_two_counts():
    # Historical figure only. It is not a prediction for the Go2 controller.
    grid = {tuple(x) for x in p.grid("full")}
    markers = ["1234567", "1234567", "234567", "34567", "4567", "57", "", "7", ""]
    accepted = {(h, G[int(j) - 1]) for h, columns in zip(H, markers) for j in columns}
    d, c = policies(grid, accepted)
    assert (len(accepted), len(d), len(c)) == (32, 35, 30)
    assert d - accepted == {(.4, .8), (.8, .8), (.8, 1.6)}
    assert accepted - c == {(1.6, 1.6), (.4, 1.6)}
    # Different simultaneous family from the current grid.
    assert cp_lower(256, 256, .05 / 1772) == pytest.approx(.95991, abs=.000005)
    assert cp_lower(255, 256, .05 / 1772) < .95
