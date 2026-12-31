"""No Isaac, trained policy, or hidden phase oscillator is used in this arm."""
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from intels00.neural import run_neural
from modules.hg_eval import Criteria, event_metrics
from modules.izh_neurons import IzhConfig, IzhNeuralCore


def _job(folder, **kw):
    settings = dict(
        pair_ms=[0.13, 0.37], topology="full", gain=0.1, current=5.0,
        device="cpu", num_envs=3, seed=7, seconds=0.4, warmup=0.1,
        criteria=asdict(Criteria()), folder=folder, save_traces=True,
    )
    return {**settings, **kw}


@pytest.mark.parametrize("pair", [[0.13, 0.37], [0.2, 0.2], [0.8, 0.3]])
def test_synchronous_path_matches_original_at_every_sample(tmp_path, pair):
    settings = _job(tmp_path / "sync", pair_ms=pair)
    sync = run_neural(settings)
    ref = run_neural({**settings, "scheduler": "reference", "folder": tmp_path / "ref"})
    assert sync["episodes"] == ref["episodes"]
    for key in ("integration_steps", "deliveries", "initial_state_sha256", "numerical_failures"):
        assert sync["diagnostics"][key] == ref["diagnostics"][key]
    with np.load(tmp_path / "sync/trace.npz") as a, np.load(tmp_path / "ref/trace.npz") as b:
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        assert np.isfinite(a["last_onset_ms"]).any()
        assert a["last_onset_ms"].dtype == np.float64
        assert a["theta"].dtype == np.float32
        assert a["theta"].shape == (80, 3, 4)
        np.testing.assert_array_equal(a["valid"], a["phase_valid"].all(axis=-1))
        np.testing.assert_array_equal(a["time_s"], np.arange(80) * 0.005)
        assert a["spike_count"].sum() > 0
    json.dumps(sync, allow_nan=False)


def test_same_seed_and_physics_boundaries(tmp_path):
    settings = _job(tmp_path, seconds=0.040, warmup=0.0, pair_ms=[1.6, 1.6])
    one = run_neural(settings)["diagnostics"]
    assert one["integration_steps"] == 32  # 25 grid stops + 7 extra physics cuts
    assert one["substep_histogram_ticks"]["1600000"] == 18
    assert one["deliveries"] == 25
    assert one["max_clock_error_ms"] < 1e-10
    other = run_neural({**settings, "pair_ms": [0.4, 1.6], "save_traces": False})["diagnostics"]
    assert other["integration_steps"] == 104
    assert one["initial_state_sha256"] == other["initial_state_sha256"]
    assert one["current_actual"] == other["current_actual"] == pytest.approx(5)
    core = IzhNeuralCore(IzhConfig(seed=settings["seed"]), num_envs=3, dtype=torch.float32)
    with np.load(tmp_path / "trace.npz") as trace:
        np.testing.assert_array_equal(trace["initial_v"], core.v.numpy())
        np.testing.assert_array_equal(trace["initial_u"], core.u.numpy())


def test_complete_neural_cycles_are_scored_without_gait(tmp_path):
    job = _job(tmp_path, seconds=2.5, warmup=0.5, pair_ms=[0.2, 0.2])
    out = run_neural(job)
    with np.load(tmp_path / "trace.npz") as data:
        assert (data["valid"][100:].mean(axis=0) >= Criteria().min_readout_fraction).all()
        for i, episode in enumerate(out["episodes"]):
            assert episode["gait"] == {"ok": None, "reason": "not_simulated"}
            onset = data["last_onset_ms"][100:, i]
            events = [np.unique(x[x >= 500]) * 0.001 for x in onset.T]
            expected = event_metrics(events, Criteria())
            assert "period_s" in expected
            for key, value in expected.items():
                assert episode["cpg"][key] == value
    json.dumps(out, allow_nan=False)


def test_no_inter_module_edges_ignores_gain(tmp_path):
    a = _job(tmp_path / "zero", topology="none", seconds=.12, warmup=0, gain=0.0)
    b = {**a, "folder": tmp_path / "positive", "gain": 0.3}
    assert run_neural(a) == run_neural(b)
    with np.load(tmp_path / "zero/trace.npz") as left, np.load(tmp_path / "positive/trace.npz") as right:
        for key in ("theta", "last_onset_ms", "spike_count", "burst_count"):
            np.testing.assert_array_equal(left[key], right[key])
        assert left["spike_count"].sum() > 0


def test_no_drive_no_fabricated_rhythm(tmp_path):
    out = run_neural(_job(tmp_path, current=0, save_traces=False, seconds=.03, warmup=0))
    assert all(x["cpg"]["reason"] == "readout_lost" for x in out["episodes"])
    assert not (tmp_path / "trace.npz").exists()


@pytest.mark.parametrize("kw", [
    {"seconds": 0.403}, {"warmup": 0.4}, {"pair_ms": [0.0000001, 0.5]},
    {"scheduler": "approximate"}, {"current": -1.0}, {"current": 50.0},
])
def test_reject_ambiguous_clocks_or_drive(tmp_path, kw):
    with pytest.raises(ValueError):
        run_neural(_job(tmp_path, **kw))
