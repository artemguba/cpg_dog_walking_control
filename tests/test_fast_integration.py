"""Production entry points and strict compatibility tests for accelerated simulation."""
import json
from pathlib import Path
import shutil
import numpy as np
import pytest
import torch

from intels00.__main__ import main, parser
from intels00.protocol import build_spec
from intels00.fast.precompute_cpg import _packed, precompute
from intels00.fast.offline import initial
from modules.izh_neurons import IzhConfig, IzhNeuralCore


def test_supported_plans(capsys):
    main(["--plan", "--profile", "full", "--refinements", "3", "--engine", "cuda"])
    spec = json.loads(capsys.readouterr().out)
    assert spec["engine"] == "cuda" and spec["device"] == "cuda:0" and spec["verify_reset"]
    assert spec["batches"] == 375 and spec["replicates_total"] == 96000
    for extra in (["--engine", "cpp"], ["--plan-dir", "ignored"],
                  ["--engine", "cuda", "--checkpoint", "bad.pt", "--topologies", "full"],
                  ["--mode", "neural", "--engine", "cuda", "--device", "cpu"],
                  ["--mode", "neural", "--verify-reset"]):
        with pytest.raises(SystemExit):
            main(["--plan", *extra])


def test_boundary_profile_uses_pilot_endpoints_and_reference(capsys):
    def plan(profile):
        main(["--plan", "--profile", profile, "--mode", "neural", "--engine", "cuda"])
        return json.loads(capsys.readouterr().out)

    spec, pilot = plan("boundary"), plan("pilot")
    assert spec["topologies"] == ["none", "chain", "ring", "star", "full"]
    assert spec["batches"] == 155 and spec["replicates_total"] == 4960
    for k in ("corners", "seconds", "warmup", "num_envs", "seed", "criteria"):
        assert spec[k] == pilot[k]
    assert len(spec["grid"]) == 27 and [.65, 1.6] in spec["grid"]
    overlap = [p for p in spec["grid"] if p in pilot["grid"]]
    assert overlap == [[h, g] for h in (.4, .8) for g in (.8, 1.6, 3.2)]


@pytest.mark.parametrize("topology", ["full", "star", "none", "chain", "ring"])
@pytest.mark.parametrize("base", [8, 20])
def test_lookup_uses_torch_matmul(topology, base):
    n = 256
    w = IzhNeuralCore(IzhConfig(topology=topology), num_envs=n).weights
    lut = _packed(w, n, base)[8:]
    generator = torch.Generator().manual_seed(7)
    counts = torch.randint(base, (n, 8), generator=generator)
    places = torch.tensor([base ** (i//2) for i in range(8)])
    codes = (counts[:, None, :] * (w != 0)[None, :, :] * places).sum(-1)
    actual = lut[codes, torch.arange(8)]
    assert torch.equal(actual, counts.float() @ w.T)


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")
def test_neural_cli(tmp_path):
    a, b = tmp_path / "compiled", tmp_path / "native"
    cmd = ["--mode", "neural", "--seconds", ".08", "--warmup", "0", "--num-envs", "3"]
    plans = tmp_path / "plans"
    compiled = [*cmd, "--output", str(a), "--engine", "cpp", "--plan-dir", str(plans)]
    main([*compiled, "--limit", "2"])
    assert not json.loads((a / "status.json").read_text())["complete"]
    main([*compiled, "--verify"])
    main([*cmd, "--output", str(b)])
    assert len(list(plans.glob("*.npz"))) == 7
    assert json.loads((a / "status.json").read_text())["complete"]
    for path in a.glob("*/*/result.json"):
        other = b / path.relative_to(a)
        assert json.loads(path.read_text())["episodes"] == json.loads(other.read_text())["episodes"]
        with np.load(path.with_name("trace.npz")) as x, np.load(other.with_name("trace.npz")) as y:
            for name in x:
                np.testing.assert_array_equal(x[name], y[name])
    with pytest.raises(SystemExit):
        main([*cmd, "--output", str(a)])


def test_refuse_mutated_or_live_state():
    spec = build_spec(parser().parse_args(["--mode", "neural", "--engine", "cpp"]))
    cpg = initial(dict(spec, topology="full", pair_ms=[.2, .4]))
    with pytest.raises(ValueError, match="engine"):
        precompute(cpg, 1, "cuda")
    cpg._izh.cfg.a = .001
    with pytest.raises(ValueError, match="Unsupported"):
        precompute(cpg, 1, "cpp")
    cpg._izh.cfg.a = .005
    cpg.advance(.005)
    with pytest.raises(ValueError, match="reset"):
        precompute(cpg, 1, "cpp")
