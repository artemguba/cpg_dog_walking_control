import csv
import json
from pathlib import Path

import pytest

from intels00.__main__ import main


def read(path):
    return json.loads(path.read_text())


def test_resume_manifest_completion_and_hash_verification(tmp_path, capsys):
    out = tmp_path / "test"
    cmd = ["--mode", "neural", "--seconds", ".04", "--warmup", "0", "--output", str(out)]
    main(cmd + ["--limit", "1"])
    result = next(out.glob("*/*/result.json"))
    mtime = result.stat().st_mtime_ns
    assert len(read(out/"status.json")["missing"]) == 6
    assert not (out / "maps.svg").exists()
    with pytest.raises(SystemExit):
        main(cmd + ["--current", "4"])
    assert "different experiment" in capsys.readouterr().err
    main(cmd + ["--references-only"])
    assert len(read(out/"status.json")["missing"]) == 3
    assert (out/"references.csv").is_file()
    main(cmd)
    assert read(out/"status.json")["complete"]
    assert result.stat().st_mtime_ns == mtime
    with (out / "map_cells.csv").open() as f:
        cells = list(csv.DictReader(f))
    assert len(cells) == 6
    assert all(r["metric"] == "cpg" and r["status"] == "unresolved" for r in cells)
    rebuild = ["--summarize", "--verify", "--output", str(out)]
    main(rebuild)
    trace = result.with_name("trace.npz")
    trace.write_bytes(b"x" + trace.read_bytes()[1:])
    with pytest.raises(SystemExit):
        main(rebuild)
    assert "checksum mismatch" in capsys.readouterr().err


def test_reject_unpaired_starts(tmp_path, capsys):
    cmd = ["--mode", "neural", "--seconds", ".02", "--warmup", "0", "--no-traces",
           "--output", str(tmp_path), "--limit", "2"]
    main(cmd)
    result = next(tmp_path.glob("*/*/result.json"))
    data = read(result)
    data["diagnostics"]["initial_state_sha256"] = "other"
    result.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(["--summarize", "--output", str(tmp_path)])
    assert "Unpaired initial states" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [["--seconds", "2.011"], ["--current", "0"], ["--seed", "-1"],
                                  ["--num-envs", "0"], ["--gain", "-.1"], ["--topologies", "ring", "ring"],
                                  ["--mode", "neural", "--checkpoint", "model.pt"]])
def test_bad_plan_fails_without_isaac(bad):
    with pytest.raises(SystemExit):
        main(["--plan"] + bad)


def test_full_plan_is_offline_and_deduplicated(tmp_path, capsys):
    main(["--plan", "--profile", "full", "--refinements", "3", "--output", str(tmp_path)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["batches"] == 375 and plan["replicates_total"] == 96000
    assert not list(Path(tmp_path).iterdir())
