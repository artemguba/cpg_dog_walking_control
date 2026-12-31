"""Protocol invariants. No simulator or trained weights required."""
import json

import pytest
import torch

from noisebench.metrics import EpisodeMetrics


def batch(n=1):
    return (torch.tensor([[2., -4., .3]]).repeat(n, 1),
            torch.tensor([[.4, 0.]]).repeat(n, 1), torch.ones(n),
            torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool))


def test_first_episode_boundaries_ignore_autoreset_and_successors():
    xyz, v, up, done, unsafe = batch(4)
    m = EpisodeMetrics(xyz, 3, .02, 1)
    for k in range(3):
        xyz[:, 0] = 2 + (k + 1) * .008
        done.zero_()
        done[k] = True
        xyz[k] = float("nan")
        unsafe[k] = True
        m.update(xyz, v, up, done, unsafe)
    r = m.rows()
    json.dumps(r, allow_nan=False)
    assert [a["reason"] for a in r] == ["reset", "reset", "reset", "success"]
    assert [a["samples"] for a in r] == [0, 1, 2, 3]
    assert [a["steps"] for a in r] == [1, 2, 3, 3]
    assert [a["exposure"] for a in r] == [False, True, True, True]
    assert r[0]["rmse_m_s"] is None and r[0]["progress_m"] is None
    assert r[1]["progress_m"] == pytest.approx(.008, abs=1e-6)
    assert r[3]["success"] is True


def test_world_displacement_maximum_lateral_error_and_vector_rmse():
    xyz, v, up, done, unsafe = batch(5)
    m = EpisodeMetrics(xyz, 2, 15., 0)
    v[1, 0] = .06  # small enough RMSE but little progress
    v[3, 1] = .36
    v[4, 1] = .35
    for k in range(2):
        xyz[:, 0] = 2. + torch.tensor([6., .9, 6., 6., 4.8]) * (k + 1)
        xyz[2, 1] = -4. if k else -5.01
        xyz[4, 1] = -3.
        up[4], xyz[4, 2] = .3, .16
        m.update(xyz, v, up, done, unsafe)
    r = m.rows()
    assert [a["reason"] for a in r] == ["success", "progress", "lateral", "tracking", "success"]
    assert r[2]["max_abs_dy_m"] == pytest.approx(1.01)
    assert r[3]["rmse_m_s"] == pytest.approx(.36)
    assert r[4]["progress_m"] == pytest.approx(9.6)


def test_latched_failures_and_strict_json():
    xyz, v, up, done, unsafe = batch(7)
    xyz[6, 2] = float("inf")
    m = EpisodeMetrics(xyz, 2, .02, 0)
    xyz[0, 2] = .159
    up[1] = .299
    unsafe[2] = True
    v[3, 1] = float("nan")
    xyz[4, 0] = float("inf")
    up[5] = -float("inf")
    m.update(xyz, v, up, done, unsafe)
    m.update(*batch(7))
    r = m.rows()
    json.dumps(r, allow_nan=False)
    assert [a["reason"] for a in r] == ["low_height", "tilt", "unsafe"] + ["nonfinite"] * 4
    assert all(not a["success"] for a in r)
    assert all(a["exposure"] for a in r[:6]) and not r[6]["exposure"]
    assert r[6]["min_height_m"] is None


def test_no_host_tensor_reads_in_update(monkeypatch):
    x = batch()
    m = EpisodeMetrics(x[0], 1, .02, 0)

    def unexpected(*args):
        raise AssertionError("tensor synchronized in update")

    for name in ("item", "tolist", "cpu", "__bool__", "numpy", "__float__", "__int__"):
        monkeypatch.setattr(torch.Tensor, name, unexpected)
    m.update(*x)


def test_invalid_shapes_flags_and_horizon():
    xyz, v, up, done, unsafe = batch()
    for steps, dt, start in ((0, .02, 0), (1, .02, 1), (2, 0., 0), (1, float("nan"), 0)):
        with pytest.raises(ValueError):
            EpisodeMetrics(xyz, steps, dt, start)
    m = EpisodeMetrics(xyz, 1, .02, 0)
    with pytest.raises(ValueError):
        m.update(xyz, v, up[:, None], done, unsafe)
    with pytest.raises(ValueError):
        m.update(xyz, v, up, done, unsafe.long())
    with pytest.raises(RuntimeError):
        m.rows()
    m.update(xyz, v, up, done, unsafe)
    with pytest.raises(RuntimeError):
        m.update(xyz, v, up, done, unsafe)


def test_start_per_environment_and_immutable_schedule():
    xyz, v, up, done, unsafe = batch(3)
    starts = torch.arange(3)
    m = EpisodeMetrics(xyz, 3, .02, starts)
    starts.zero_()
    for k in range(3):
        done.fill_(k == 1)
        m.update(xyz, v, up, done, unsafe)
    r = m.rows()
    assert [a["start_tick"] for a in r] == [0, 1, 2]
    assert [a["exposure"] for a in r] == [True, True, False]
    for bad in (torch.tensor([-1, 1, 2]), torch.tensor([2, 1, 3]), torch.arange(2), starts.float()):
        with pytest.raises(ValueError):
            EpisodeMetrics(xyz, 3, .02, bad)
