"""Protocol audit and paired estimates from synthetic first-episode banks."""
import hashlib
import json

import pytest

from noisebench.report import HOLDS, KINDS, main, summarize


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write_bank(root, seeds=(11,), terrains=("flat",)):
    for seed in seeds:
        for terrain in terrains:
            for kind in KINDS:
                names = ["clean", *HOLDS, "ou80"]
                doc = {
                    "schema": 1, "complete": True, "interface": "matched45", "kind": kind,
                    "train_seed": seed, "seed": 56191, "training": "robust", "budget": 4096,
                    "terrain": terrain, "num_envs": 2, "steps": 1500, "scenario_names": names,
                    "checkpoint_sha256": digest(f"{seed}_{kind}"), "initial_robot": digest(terrain),
                    "spike_feedback": .1, "rows": [],
                }
                for name in names:
                    for env in range(2):
                        # On holds: izh 100% flat, 50% rough. Phase 50% on both.
                        success = (name == "clean" or (name in HOLDS and (
                            (kind == "izh" and (terrain == "flat" or env == 0)) or
                            (kind == "phase" and env == 0) or (kind == "snn" and seed % 2 == 0))))
                        early = not success and env == 0
                        doc["rows"].append({
                            "scenario": name, "env_id": env, "start_tick": 300 + env,
                            "steps": 5 if early else 1500, "success": success,
                            "walking_success": success or not early, "exposure": not early,
                            "reason": "success" if success else "reset" if early else "unsafe",
                        })
                path = root / str(seed) / terrain / kind / "evaluation.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(doc))


def mutate(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def test_balanced_estimand_no_survivorship_or_extra_scenarios(tmp_path):
    write_bank(tmp_path, terrains=("flat", "rough"))
    mutate(tmp_path / "11/flat/izh/evaluation.json", lambda d: d["rows"].reverse())
    report = summarize(tmp_path)
    assert report["inference"] == "descriptive_only"
    assert report["contrasts"]["izh_minus_phase"] == {
        "primary": True, "hold_difference": .25, "hold_difference_by_train_seed": {"11": .25},
        "clean_difference": 0.,
    }
    assert report["contrasts"]["izh_minus_gru"]["hold_difference"] == .75
    assert report["outcomes"]["gru"]["hold"] == {
        "episodes": 24, "strict_success": 0., "walking_success": .5, "exposure": .5,
        "reasons": {"reset": 12, "unsafe": 12},
    }
    assert report["outcomes"]["izh"]["by_scenario"]["ou80"]["strict_success"] == 0.
    assert report["outcomes"]["izh"]["clean"]["strict_success"] == 1.


def test_bootstrap_independent_pairs_and_interval_family(tmp_path):
    write_bank(tmp_path, seeds=range(5))
    result = summarize(tmp_path)
    assert result == summarize(tmp_path)
    assert result["inference"] == "paired_seed_percentile_bootstrap"
    for other, delta in (("phase", .5), ("gru", 1.)):
        ci = result["contrasts"]["izh_minus_" + other]["interval"]
        assert ci["level"] == .975 and ci["lower"] == ci["upper"] == delta
        assert ci["degenerate"]
    alt = result["contrasts"]["izh_minus_snn"]
    assert alt["hold_difference"] == pytest.approx(.4)
    assert alt["interval"]["level"] == .95
    assert alt["interval"]["lower"] < .4 < alt["interval"]["upper"]


@pytest.mark.parametrize("change", [
    lambda d: d.update(interface="tonic88"),
    lambda d: d.update(complete=False),
    lambda d: d.update(budget=5),
    lambda d: d.update(training="clean"),
    lambda d: d.update(seed=4),
    lambda d: d.update(initial_robot=digest("wrong")),
    lambda d: d.update(spike_feedback=0.),
    lambda d: d.update(checkpoint_sha256=digest("11_phase")),
    lambda d: d.update(checkpoint_sha256="wrong"),
    lambda d: d.update(num_envs=1),
    lambda d: d["rows"].pop(),
    lambda d: d["rows"][0].update(env_id=1),
    lambda d: d["rows"][1].update(success=1),
    lambda d: d["rows"][1].update(walking_success=False),
    lambda d: d["rows"][1].update(exposure=False),
    lambda d: d["rows"][1].update(reason="reset"),
    lambda d: d["rows"][1].update(start_tick=40),
    lambda d: [r.update(start_tick=10) for r in d["rows"]],
    lambda d: d["scenario_names"].reverse(),
    lambda d: d["scenario_names"].remove("hold10"),
    lambda d: d["rows"][0].update(rmse_m_s=float("nan")),
])
def test_reject_unmatched_or_inconsistent_rows(tmp_path, change):
    write_bank(tmp_path)
    mutate(tmp_path / "11/flat/izh/evaluation.json", change)
    with pytest.raises(ValueError):
        summarize(tmp_path)


def test_require_full_grid_and_new_destination(tmp_path):
    with pytest.raises(ValueError):
        summarize(tmp_path)
    write_bank(tmp_path)
    output = tmp_path / "new/results.json"
    args = ["--root", str(tmp_path), "--output", str(output)]
    main(args)
    assert json.loads(output.read_text()) == summarize(tmp_path)
    with pytest.raises(SystemExit):
        main(args)
    original = tmp_path / "11/flat/izh/evaluation.json"
    (tmp_path / "evaluation.json").write_bytes(original.read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(tmp_path)


@pytest.mark.parametrize("change", [
    lambda d: d.update(train_seed=15, checkpoint_sha256=digest("15_izh")),
    lambda d: d.update(checkpoint_sha256=digest("123_izh")),
])
def test_missing_actor_and_checkpoint_change_between_terrains(tmp_path, change):
    write_bank(tmp_path, terrains=("flat", "rough"))
    mutate(tmp_path / "11/rough/izh/evaluation.json", change)
    with pytest.raises(ValueError):
        summarize(tmp_path)
