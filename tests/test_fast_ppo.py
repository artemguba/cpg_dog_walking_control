"""Exercise the stateful PPO kernel against the native controller without Kit."""
import shutil

import pytest
import torch

from intels00.fast.live import enable_live
from modules.cpg import CPGCfg
from modules.multiclock_cpg import MultiClockCPG


pytestmark = pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")


def _controller(*, h_s=.00005, g_s=.0001):
    cfg = CPGCfg()
    cfg.use_fixed_initialization = True
    cfg.hip_length = .0955
    cfg.hip_y_left_sign = 1
    cfg.fixed_robot_height = .30
    cfg.fixed_ground_clearance = .05
    cfg.fixed_ground_penetration = .005
    cpg = MultiClockCPG(device="cpu", num_envs=7, config=cfg, backend="izh",
                        h_s=h_s, g_s=g_s, topology="full", coupling_strength=.1,
                        izh_config={"seed": 50001})
    cpg.reset(torch.arange(cpg.num_envs))
    return cpg


def _assert_same(live, native, frame):
    for actual, expected, fields in (
        (live, native, ("_mu", "_r", "_r_dot", "_r_ddot", "_theta", "_theta_dot",
                        "phase_valid", "_pending_spikes")),
        (live._izh, native._izh, ("v", "u", "syn", "current", "spike_trace", "time_ms",
                                  "spike_count", "last_spike_ms", "burst_count",
                                  "last_onset_ms", "period_ms", "numerical_failure")),
        (live.clock, native.clock, ("ticks", "integration_count", "delivery_count")),
    ):
        for field in fields:
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field),
                                       rtol=0, atol=0, equal_nan=True,
                                       msg=lambda error: f"Frame {frame}, {field}: {error}")
    assert torch.equal(live.get_cpg_states(normalize=True), native.get_cpg_states(normalize=True))
    assert torch.equal(live.foot_positions(), native.foot_positions())


@torch.inference_mode()
def test_live_cpp_matches_native_with_changing_amplitudes_and_partial_reset():
    native, live = _controller(), _controller()
    enable_live(live, engine="cpp")
    generator = torch.Generator().manual_seed(7)
    for frame in range(48):
        if frame == 32:
            # Clear established bursts for two rows while the rest keep evolving.
            ids = torch.tensor([5, 0])
            assert native.phase_valid[ids].any()
            native.reset(ids)
            live.reset(ids)
            _assert_same(live, native, frame)
        if frame % 4 == 0:
            # The tonic policy updates eight amplitudes at 50 Hz, physics at 200 Hz.
            actions = torch.rand((native.num_envs, 12), generator=generator) - .5
            actions[:, 8:] = 0
            native.latch_actions(actions)
            live.latch_actions(actions)
        native.advance(.005)
        live.advance(.005)
        _assert_same(live, native, frame)

    assert live._izh.spike_count.sum() > 0
    assert live._izh.burst_count.max() >= 2
    assert live.valid.tolist() == [False, True, True, True, True, False, True]
    assert live.clock.integration_count.unique().tolist() == [1600, 4800]
    assert live.clock.delivery_count.unique().tolist() == [800, 2400]


@torch.inference_mode()
def test_live_cpp_rejects_wrong_physics_step_before_advancing():
    live = _controller()
    enable_live(live, engine="cpp")
    with pytest.raises(ValueError):
        live.advance(.004)
    _assert_same(live, _controller(), 0)


@pytest.mark.parametrize("h_s,g_s", [(.0001, .0001), (.00005, .0002)])
def test_live_cpp_rejects_other_neural_clocks(h_s, g_s):
    cpg = _controller(h_s=h_s, g_s=g_s)
    with pytest.raises(ValueError):
        enable_live(cpg, engine="cpp")


def test_training_preflight_preserves_rng_controller_and_fails_closed(monkeypatch):
    from intels00.fast import live
    cpg, reference = _controller(), _controller()
    initial_rng = torch.random.get_rng_state()
    live.verify_live(cpg, "cpp")
    _assert_same(cpg, reference, 0)
    assert torch.equal(torch.random.get_rng_state(), initial_rng)
    assert "advance" not in vars(cpg)

    # A missing kernel update must abort validation before the model is installed.
    monkeypatch.setattr(live, "launch", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="mismatch"):
        live.verify_live(cpg, "cpp")
    assert "advance" not in vars(cpg)
    _assert_same(cpg, reference, 0)
    assert torch.equal(torch.random.get_rng_state(), initial_rng)


def test_tonic_task_checks_before_installing_live_kernel(monkeypatch):
    from types import SimpleNamespace
    from test_tonic_velocities import _env_classes
    from intels00.fast import live

    tonic, parent = _env_classes()
    model = _controller()
    def init(env, cfg, render_mode, **kwargs):
        env.device, env.num_envs = "cpu", model.num_envs
        env.cpg, env._episode_sums = model, {}
    monkeypatch.setattr(parent, "__init__", init)
    monkeypatch.setattr(parent, "physics_dt", .005, raising=False)
    calls = []
    monkeypatch.setattr(live, "verify_live", lambda obj: calls.append(("verify", obj)))
    monkeypatch.setattr(live, "enable_live", lambda obj: calls.append(("enable", obj)))
    cfg = SimpleNamespace(tonic_live_cpg=False, decimation=4, cpg_fixed_current=5.,
                          cpg_backend="izh", action_scale=.5, cpg_config=model.cfg)
    tonic(cfg)
    assert not calls
    cfg.tonic_live_cpg = True
    tonic(cfg)
    assert calls == [("verify", model), ("enable", model)]
