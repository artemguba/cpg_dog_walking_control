"""CLI and immutable campaign lifecycle using a fake subprocess only."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from noisebench import campaign


def _args(root, profile="pilot"):
    return ["--root", str(root), "--profile", profile, "--seeds", "101",
            "--updates", "2", "--train-envs", "4", "--eval-envs", "2",
            "--spike-feedback", "0.1", "--execute"]


def _mock(monkeypatch, changes=None):
    calls = []

    def worker(command, check):
        calls.append(command)
        assert check and command[1:3] == ["-m", "noisebench"]
        cfg = dict(zip(command[4::2], command[5::2], strict=True))
        path = Path(cfg["--output"])
        assert not path.exists()
        path.mkdir(parents=True)
        seed, n = int(cfg["--seed"]), int(cfg["--num-envs"])
        if command[3] == "train":
            data = f"{seed}-{cfg['--kind']}".encode()
            (path / "policy.pt").write_bytes(data)
            doc = dict(complete=True, kind=cfg["--kind"], train_seed=seed, training=cfg["--training"],
                       budget=n * 48 * int(cfg["--updates"]), spike_feedback=float(cfg["--spike-feedback"]),
                       checkpoint_sha256=hashlib.sha256(data).hexdigest())
            filename = "training.json"
        else:
            assert command[3] == "eval"
            policy = Path(cfg["--checkpoint"])
            doc = json.loads(policy.with_name("training.json").read_text())
            profile = cfg["--profile"]
            names = [c.name for c in campaign.cases(profile)]
            schedule = campaign.starts(n, seed, profile, "cpu").tolist()
            rows = [dict(scenario=s, env_id=i, start_tick=t, exposure=False, steps=2,
                         success=False, walking_success=False, reason="reset")
                    for s in names for i, t in enumerate(schedule)]
            doc.update(schema=1, seed=seed, interface="matched45", terrain=cfg["--terrain"],
                       profile=profile, steps=125 if profile == "smoke" else 1500, initial_robot="0"*64,
                       num_envs=n, scenario_names=names, rows=rows)
            filename = "evaluation.json"
        if changes:
            changes(doc, command[3])
        (path / filename).write_text(json.dumps(doc))

    monkeypatch.setattr(campaign.subprocess, "run", worker)
    return calls


@pytest.mark.parametrize("profile,n", [("smoke", 3), ("primary", 7), ("pilot", 14), ("stress", 24)])
def test_dry_plan_no_files_and_exact_counts(tmp_path, profile, n, capsys, monkeypatch):
    calls = _mock(monkeypatch)
    root = tmp_path / "new root"
    campaign.main(_args(root, profile)[:-1] + ["--seeds", "21", "22"])
    matrix = json.loads(capsys.readouterr().out)
    assert matrix["first_episodes"] == 2 * 4 * 2 * 2 * n
    assert matrix["training_transitions"] == 8 * 48 * 2 * 4
    assert matrix["processes"] == len(matrix["jobs"]) == 24
    assert not calls and not root.exists()


@pytest.mark.parametrize("profile", ["smoke", "pilot", "primary"])
def test_verify_resume_and_no_overwrite(tmp_path, monkeypatch, profile):
    calls = _mock(monkeypatch)
    args = _args(tmp_path, profile)
    campaign.main(args)
    assert len(calls) == 12
    assert (tmp_path / "report.json").exists() == (profile != "smoke")
    campaign.main(args)
    assert len(calls) == 12
    with pytest.raises(SystemExit):
        campaign.main(args + ["--updates", "3"])
    (tmp_path / "train/101/izh/policy.pt").write_bytes(b"modified")
    with pytest.raises(SystemExit):
        campaign.main(args)
    assert len(calls) == 12


@pytest.mark.parametrize("bad", ["seed", "complete", "profile", "initial_robot", "checkpoint_sha256", "rows", "steps"])
def test_invalid_worker_output_stops_immediately(tmp_path, monkeypatch, bad):
    def damage(doc, mode):
        if mode == "eval":
            doc[bad] = None

    calls = _mock(monkeypatch, damage)
    with pytest.raises(SystemExit):
        campaign.main(_args(tmp_path, "smoke"))
    assert len(calls) == 2
    assert not (tmp_path / "report.json").exists()


def test_child_exit_recovery_and_incomplete_state(tmp_path, monkeypatch):
    calls = _mock(monkeypatch)
    original = campaign.subprocess.run

    def stop(command, check):
        if len(calls) == 1:
            raise subprocess.CalledProcessError(5, command)
        original(command, check)

    monkeypatch.setattr(campaign.subprocess, "run", stop)
    with pytest.raises(SystemExit):
        campaign.main(_args(tmp_path))
    assert len(calls) == 1
    monkeypatch.setattr(campaign.subprocess, "run", original)
    campaign.main(_args(tmp_path))
    assert len(calls) == 12
    partial = tmp_path / "eval/101/izh/flat/evaluation.json"
    partial.write_text('{"complete":false}')
    with pytest.raises(SystemExit):
        campaign.main(_args(tmp_path))
    assert len(calls) == 12


def test_reject_implicit_expensive_launch_and_duplicate_seeds(tmp_path, monkeypatch):
    calls = _mock(monkeypatch)
    with pytest.raises(SystemExit):
        campaign.main(["--execute", "--root", str(tmp_path)])
    with pytest.raises(SystemExit):
        campaign.main(_args(tmp_path) + ["--seeds", "4", "4"])
    assert not calls and not list(tmp_path.iterdir())
