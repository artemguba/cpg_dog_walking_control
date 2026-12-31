"""Rebuild pre-fix Go2 runs without Isaac or changes to the archived observations."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from intels00.__main__ import parser
from intels00.protocol import build_spec, pairs
from intels00.report import summarize
from intels00.storage import make_job, write_cell, write_json


def _initial(n):
    # Keep the byte order of the original rollout's initial_robot_sha256.
    return {
        "v": np.full((n, 8), -65., dtype=np.float32),
        "u": np.full((n, 8), -13., dtype=np.float32),
        "root_pos_w": np.tile(np.array([0., 0., .3], dtype=np.float32), (n, 1)),
        "root_quat_w": np.tile(np.array([.8, .6, 0., 0.], dtype=np.float32), (n, 1)),
        "root_lin_vel_b": np.zeros((n, 3), dtype=np.float32),
        "root_ang_vel_b": np.zeros((n, 3), dtype=np.float32),
        "joint_pos": np.zeros((n, 12), dtype=np.float32),
        "joint_vel": np.zeros((n, 12), dtype=np.float32),
    }


def _hash(arrays):
    return hashlib.sha256(b"".join(x.tobytes() for x in arrays)).hexdigest()


def _archive(out, change=None, *, traces=True):
    spec = build_spec(parser().parse_args(["--mode", "isaac", "--profile", "smoke"]))
    spec["save_traces"] = traces
    write_json(out / "manifest.json", spec)
    n = spec["num_envs"]
    score = dict(ok=True, reason="ok", period_s=[.3] * 4, phase_cycles=[0., .5, .5, 0.])
    episode = dict(ending="completed", rhythm=score, cpg=score, gait=score)
    for i, pair in enumerate(pairs(spec)):
        job = make_job(out, spec, "full", pair)
        folder = Path(job["folder"])
        folder.mkdir(parents=True)
        state = _initial(n)
        if i == 1 and change is not None:
            if change == "signed_zero":
                state["root_lin_vel_b"][2, 1] = -0.
            elif change == "opposite_quaternion":
                state["root_quat_w"][2] *= -1
            elif change == "root_quat_w":
                state["root_quat_w"][2, 1] *= -1
            else:
                # Even a single representable change must not be suppressed by allclose.
                x = state[change][2, -1]
                state[change][2, -1] = np.nextafter(x, np.float32(1.))
        arrays = list(state.values())
        diag = dict(scope="go2_tonic", initial_state_sha256=_hash(arrays[:2]),
                    initial_robot_sha256=_hash(arrays[2:]))
        if traces:
            np.savez_compressed(folder / "trace.npz", **{"initial_" + k: v for k, v in state.items()})
        write_cell(job, dict(diagnostics=diag, episodes=[episode] * n))
    return spec


def _records(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("change,traces", [
    ("signed_zero", True), ("opposite_quaternion", True), (None, False),
])
def test_equivalent_go2_starts_rebuild_without_rewriting_inputs(tmp_path, change, traces):
    spec = _archive(tmp_path, change, traces=traces)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    status = summarize(tmp_path, spec)
    assert status["complete"] and status["pairing_ok"]
    differences = [row for row in _records(tmp_path / "pairing.csv") if row["status"] != "identical"]
    if change:
        assert len(differences) == 1
        row = differences[0]
        assert row["status"] == ("signed_zero" if change == "signed_zero" else "equivalent_quaternion")
        assert row["env_index"] == "2" and float(row["max_abs_delta"]) == 0
    else:
        assert differences == []
    assert len(_records(tmp_path / "absolute.csv")) == 7
    summary = _records(tmp_path / "summary.csv")
    assert len(summary) == 3 and all(r["joint_pass"] == "4" for r in summary)
    assert (tmp_path / "maps.svg").is_file()
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize("change,traces", [
    ("root_pos_w", True), ("root_quat_w", True), ("v", True), ("u", True),
    ("signed_zero", False), ("v", False),
])
def test_go2_mismatch_keeps_only_absolute_results(tmp_path, change, traces):
    spec = _archive(tmp_path, change, traces=traces)
    relative = ("summary.csv", "map_cells.csv", "map_summary.csv", "maps.svg")
    for name in relative:
        (tmp_path / name).write_text("stale")
    with pytest.raises(ValueError, match="Unpaired initial states"):
        summarize(tmp_path, spec)
    assert len(_records(tmp_path / "absolute.csv")) == 7
    issues = [row for row in _records(tmp_path / "pairing.csv") if row["status"] != "identical"]
    assert len(issues) == 1
    issue = issues[0]
    assert issue["cell"] == "full/h0.2_g0.2"
    assert issue["group"] == ("neural" if change in {"v", "u"} else "robot")
    if traces:
        assert issue["field"] == "initial_" + change and issue["status"] == "mismatch"
        assert issue["env_index"] == "2" and float(issue["max_abs_delta"]) > 0
    else:
        assert issue["status"] == "unverified_no_trace"
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["acquisition_complete"] and not status["complete"] and not status["pairing_ok"]
    assert all(not (tmp_path / name).exists() for name in relative)


def test_inconsistent_start_hash_cannot_be_waived_as_signed_zero(tmp_path):
    spec = _archive(tmp_path, "signed_zero")
    path = tmp_path / "full/h0.2_g0.2/result.json"
    result = json.loads(path.read_text())
    result["diagnostics"]["initial_robot_sha256"] = "0" * 64
    write_json(path, result)
    with pytest.raises(ValueError, match="Initial state checksum mismatch"):
        summarize(tmp_path, spec)
    assert not (tmp_path / "summary.csv").exists()
