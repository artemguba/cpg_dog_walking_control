"""The equivalence gate must reject timing, state, event and metadata drift."""
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from intels00.fast import validate_equivalence as v
from intels00.isaac import rollout
from intels00.protocol import GRAPHS, digest, key
from intels00.storage import make_job, read_json, write_cell, write_json
from test_fast_replay import _plant, _torch_plan
from test_intels_isaac import _job


def test_suites_cover_all_smoke_cells_and_clock_types():
    quick = list(v.cases("quick"))
    assert set(row[0] for row in quick) == set(GRAPHS)
    assert min(row[1][0] for row in quick) == 0.000390625
    smoke = list(v.cases("smoke"))
    assert len({tuple(row[1]) for row in smoke}) == len(smoke) == 7
    assert all(f == 800 and graph == "full" for graph, _, f in smoke)


def test_comparator_distinguishes_sentinels_and_partial_validity():
    errors = {}
    v._check(errors, "period_ms", [np.nan, 2.], [np.nan, 2.], optional_period=True)
    v._check(errors, "last_onset_ms", [-np.inf, 2.], [-np.inf, 2.])
    assert not errors
    v._check(errors, "theta", [np.nan], [np.nan])
    v._check(errors, "valid", [[True, False]], [[False, False]])
    v._check(errors, "count", [1], [1.])
    assert set(errors) == {"theta", "valid", "count"}
    assert errors["valid"]["index"] == [0, 0]


@pytest.mark.parametrize("field", ["initial_root_quat_w", "motion_root_quat_w"])
def test_only_whole_quaternion_sign_can_change(field):
    errors = {}
    q = np.array([[.5, .5, -.5, .5], [1., -0., 0., 0.]])
    other = -q
    v._check(errors, field, q, other)
    assert not errors
    other[0, 0] *= -1
    v._check(errors, field, q, other)
    assert field in errors


def test_short_case_detects_injected_drift(monkeypatch):
    def imperfect(*args):
        plan = _torch_plan(*args)
        plan.phase_valid[0, 0, 2] = True
        plan.integration_count[-1, -1] += 1
        plan.last_onset_ms[0, 0, 1] = 2.
        return plan

    monkeypatch.setitem(sys.modules, "intels00.fast.precompute_cpg", SimpleNamespace(precompute=imperfect))
    result = v.check_case("full", [.4, .8], 4)
    assert not result["passed"]
    assert set(result["errors"]) == {"phase_valid", "integration_count", "last_onset_ms"}


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")
def test_real_compiled_nontrivial_batch_and_boundaries():
    # 7 rows also exercise non-divisible padding of the 4096-row jump table.
    result = v.check_case("ring", [.4, .8], 100, num_envs=7, seed=29)
    assert result["passed"], result["errors"]
    assert result["bursts"] > 0 and result["valid_samples"] > 0


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")
def test_extended_lookup_restarts_from_the_same_initial_state(monkeypatch):
    from intels00.fast import precompute_cpg

    bases = []
    pack = precompute_cpg._packed

    def observe(weights, n, base):
        bases.append(base)
        return pack(weights, n, base)

    monkeypatch.setattr(precompute_cpg, "_packed", observe)
    result = v.check_case("full", [.8, 6.4], 200, num_envs=4, seed=50001)
    assert bases == [8, 20]
    assert result["passed"], result["errors"]


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "intels00.fast.precompute_cpg", SimpleNamespace(precompute=_torch_plan))
    paths = (tmp_path / "native", tmp_path / "cpp")
    pair = [.4, .8]
    for folder in paths:
        folder.mkdir()
        # Smoke records kinematics for only the first four environments.
        spec = _job(folder, verify_reset=True, engine=folder.name, save_traces=True, num_envs=5)
        for k in ("pair_ms", "folder", "topology"):
            del spec[k]
        spec.update(profile="smoke", mode="isaac", topologies=["full"], grid=[pair], corners=[],
                    checkpoint_sha256=None, sample_ms=5., policy_ms=20., ref_period=.005, ref_phase=.005)
        write_json(folder / "manifest.json", spec)
        job = make_job(folder, spec, "full", pair)
        Path(job["folder"]).mkdir(parents=True)
        env = _plant(job, endings={1: {0: "fall"}, 2: {1: "timeout"}})
        if folder.name == "cpp":
            env.unwrapped._robot.data.root_lin_vel_b[:, 0] = .25
        result = rollout(env, None, job)
        result["diagnostics"]["elapsed_wall_s"] = 4. if folder.name == "native" else 1.
        write_cell(job, result)
    return paths


def _mutate(folder, change):
    """Model a genuine changed result, including a consistent new checksum."""
    path = folder / key("full", [.4, .8])
    result = read_json(path / "result.json")
    trace = path / "trace.npz"
    with np.load(trace, allow_pickle=False) as t:
        values = dict(t)
    change(values, result)
    np.savez_compressed(trace, **values)
    result.update(trace_bytes=trace.stat().st_size, trace_sha256=digest(trace))
    write_json(path / "result.json", result)


def test_first_episode_only_verified_reset_and_exact_speedup(runs, tmp_path):
    result = v.compare_directories(*runs)
    assert result["passed"] and result["rollout_speedup"] == 4.
    assert result["complete"] and result["checked"] == 1
    output = tmp_path / "compared.json"
    assert v.main(["--compare", *map(str, runs), "--json", str(output)]) == 0
    assert read_json(output) == result
    assert v.main(["--compare", *map(str, reversed(runs)), "--json", str(output)]) != 0
    assert not read_json(output)["passed"]


@pytest.mark.parametrize("index, name", [
    (0, "forces"), (4, "body_velocity"), (6, "theta"), (10, "valid"),
    (11, "failure"), (12, "burst_onsets_s"),
])
def test_report_rejects_any_live_trace_discrepancy(runs, index, name):
    def change(data, result):
        data["trace"][1, 0, index] = 123.
    _mutate(runs[1], change)
    result = v.compare_directories(*runs)
    assert not result["passed"] and "rollout_speedup" not in result
    assert name in result["cells"][0]["errors"]


def test_recorded_metrics_must_also_match(runs):
    def change(data, result):
        result["episodes"][0]["gait"]["ok"] = True
    _mutate(runs[1], change)
    report = v.compare_directories(*runs)
    assert not report["passed"] and report["cells"][0]["errors"]["episode_0"] == ["gait"]


@pytest.mark.parametrize("field", ["physx_initial_root_velocity_w", "reset_physx_vel_w"])
def test_velocity_audit_is_mandatory_even_if_trajectory_matches(runs, field):
    def change(data, result):
        data[field][0, 0] = .5
    _mutate(runs[1], change)
    report = v.compare_directories(*runs)
    assert not report["passed"] and "PhysX" in report["cells"][0]["errors"]["record"]


@pytest.mark.parametrize("field", ["joint_targets", *v.MOTION_WIDTHS])
def test_joint_targets_and_motion_are_compared_directly(runs, field):
    def change(data, result):
        data[field][0, -1, 2] += .01
    _mutate(runs[1], change)
    report = v.compare_directories(*runs)
    assert not report["passed"] and field in report["cells"][0]["errors"]


def test_post_reset_motion_is_excluded_but_cache_is_audited(runs):
    def change(data, result):
        assert not data["first_episode"][4, 0]
        data["motion_joint_target"][4, 0, 0] = np.nan
    _mutate(runs[1], change)
    assert v.compare_directories(*runs)["passed"]

    def corrupt(data, result):
        data["reset_observed_vel_b"][0, 3] = 1.
    _mutate(runs[1], corrupt)
    report = v.compare_directories(*runs)
    assert not report["passed"] and "cached" in report["cells"][0]["errors"]["record"]


def test_missing_observation_audit_is_not_a_valid_comparison(runs):
    def change(data, result):
        del result["diagnostics"]["reset_observations_verified"]

    _mutate(runs[1], change)
    report = v.compare_directories(*runs)
    assert not report["passed"] and "policy/critic" in report["cells"][0]["errors"]["record"]


def test_identical_nonfinite_physics_is_rejected(runs):
    def change(data, result):
        data["trace"][0, 0, 0] = np.inf
    for root in runs:
        _mutate(root, change)
    assert not v.compare_directories(*runs)["passed"]


@pytest.mark.parametrize("field", ["hardware", "code_sha256"])
def test_runtime_mismatch_is_not_a_paired_benchmark(runs, field):
    for folder in runs:
        path = folder / "manifest.json"
        write_json(path, {**read_json(path), "runtime": {field: folder.name}})
    with pytest.raises(ValueError, match=field):
        v.compare_directories(*runs)


def test_unequal_or_incomplete_runs_never_pass(runs):
    manifest = runs[1] / "manifest.json"
    spec = read_json(manifest)
    write_json(manifest, {**spec, "seed": spec["seed"] + 1})
    with pytest.raises(ValueError, match="seed"):
        v.compare_directories(*runs)
    write_json(manifest, spec)
    path = runs[1] / key("full", [.4, .8])
    with (path / "trace.npz").open("ab") as f:
        f.write(b"highly invalid")
    assert not v.compare_directories(*runs)["passed"]
    (path / "result.json").unlink()
    assert not v.compare_directories(*runs, partial=True)["passed"]
    (runs[0] / key("full", [.4, .8]) / "result.json").unlink()
    with pytest.raises(ValueError, match="No matching"):
        v.compare_directories(*runs, partial=True)
