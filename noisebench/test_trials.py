"""Synthetic episode/schedule tests, plus worker dispatch without Kit."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from modules.training_capture import sha256
from noisebench.__main__ import check_tonic, parser, prepare
from noisebench.actors import Actor
from noisebench.bridge import Matched
from noisebench.test_bridge import Plant, TonicWrapper
from noisebench.trials import evaluate, phase_at_fault
from noisebench.bridge import Tonic


def attach(base):
    base._contact_sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros(2, 4, 3)))
    base._feet_ids = [0, 1, 2, 3]


def test_touchdown_is_causal():
    series = np.zeros(40, dtype=bool)
    series[[4, 12, 16, 24]] = True
    assert phase_at_fault(series, 6) is None
    assert phase_at_fault(series, 14) == pytest.approx(np.pi/2)
    assert phase_at_fault(series, 16) == 0.
    assert phase_at_fault(series, 39) is None


def test_synthetic_rollouts_with_real_actor_and_traces(tmp_path):
    p = Plant()
    attach(p)
    net = Actor("gru")
    env = Matched(p, "gru", 100, False)
    result = evaluate(env, net, tmp_path, dict(profile="smoke", terrain="flat", steps=125))
    json.dumps(result, allow_nan=False)
    assert result["complete"] and len(result["rows"]) == 6
    assert {r["reason"] for r in result["rows"]} == {"progress"}
    assert [r["stale_packets"] for r in result["rows"]] == [0, 0, 4, 4, 0, 0]
    with np.load(tmp_path / "hold4.npz") as z, np.load(tmp_path / "clean.npz") as ref:
        np.testing.assert_array_equal(z["ages"][59:65, 0], [0, 1, 2, 3, 4, 0])
        np.testing.assert_array_equal(z["action_raw"][:60], ref["action_raw"][:60])
        np.testing.assert_array_equal(z["received"][60:64], z["packet"][59:60].repeat(4, axis=0))
        assert not z["action_applied"][:50].any()
        assert z["feet"].shape == (126, 2, 4)


def test_tonic_guard_and_autoreset_are_distinct(tmp_path):
    wrapper = TonicWrapper()
    attach(wrapper.unwrapped)
    env = Tonic(wrapper, lambda obs: obs["policy"][:, :20], 50001)
    result = evaluate(env, None, tmp_path, dict(profile="smoke", terrain="flat", steps=125))
    a, b = result["rows"][:2]
    assert (a["reason"], a["steps"], a["walking_steps"]) == ("unsafe", 51, 125)
    assert (b["reason"], b["samples"], b["exposure"]) == ("reset", 0, False)


def test_no_mixing_initializations(tmp_path):
    p = Plant()
    attach(p)
    reset = p.reset

    def drift():
        reset()
        p._robot.data.root_pos_w[0, 0] += .2

    p.reset = drift
    with pytest.raises(RuntimeError, match="Unpaired"):
        evaluate(Matched(p, "snn", 1, False), Actor("snn"), tmp_path,
                 dict(profile="smoke", terrain="flat", steps=125))


def test_tonic_encoder_perturbs_named_joint_only():
    wrapper = TonicWrapper()
    from noisebench.sensors import Case
    env = Tonic(wrapper, lambda obs: obs["policy"][:, :20], 50001)
    env.scenario(Case("encoder"), torch.tensor([1, 1])).reset()
    obs, *_ = env.step(torch.zeros(2, 20))
    expected = torch.ones(2, 88)
    expected[:, 6 + wrapper.unwrapped._robot.joint_names.index("FL_hip_joint")] += .08
    torch.testing.assert_close(obs["policy"], expected)
    assert torch.all(obs["critic"] == 1)


def test_metadata_requires_verified_weights(tmp_path):
    args = parser().parse_args(["train", "--kind", "snn", "--updates", "2",
                                "--num-envs", "4", "--output", str(tmp_path)])
    meta = prepare(args)
    assert meta["budget"] == 384
    policy = tmp_path / "policy.pt"
    policy.write_bytes(b"synthetic content")
    meta.update(complete=True, schema=1, checkpoint_sha256=sha256(policy))
    (tmp_path / "training.json").write_text(json.dumps(meta))
    args = parser().parse_args(["eval", "--kind", "snn", "--output", str(tmp_path / "test"),
                                "--checkpoint", str(policy), "--profile", "pilot"])
    verify = prepare(args)
    assert verify["steps"] == 1500 and verify["budget"] == 384
    policy.write_bytes(b"mismatch")
    with pytest.raises(ValueError):
        prepare(args)


def test_tonic_sidecar_mismatch(tmp_path):
    (tmp_path / "params").mkdir()
    file = tmp_path / "params/env.yaml"
    data = dict(cpg_fixed_current=5, neural_h_s=.00005, spike_g_s=.0001, action_space=20,
                observation_space=88, decimation=4, action_scale=.5, cpg_coupling_strength=.1,
                cpg_backend="izh", cpg_topology="full", cpg_config=dict(hip_y_left_sign=1),
                sim=dict(dt=.005))
    file.write_text(json.dumps(data))
    assert check_tonic(tmp_path / "model.pt") == file
    for key in ("neural_h_s", "action_space", "cpg_fixed_current", "observation_space"):
        file.write_text(json.dumps(dict(data, **{key: 1})))
        with pytest.raises(ValueError):
            check_tonic(tmp_path / "model.pt")


def test_direct_scene_physical_channels_and_reward(monkeypatch):
    import sys
    from noisebench.isaac import direct_scene

    class Base(Plant):
        def __init__(self, cfg):
            super().__init__()
            self.cfg, self.step_dt = cfg, .02
            self.reset_terminated = torch.tensor([False, True])
            self._actions = self._previous_actions = torch.zeros(2, 12)
            self._robot.data.applied_torque = torch.zeros(2, 12)

        def _update_commands(self):
            pass

    monkeypatch.setitem(sys.modules, "cpg.tasks.cpg.unitree_a1_env", SimpleNamespace(UnitreeA1Env=Base))
    env = direct_scene(SimpleNamespace(), False)
    assert env.cfg.action_space == 12 and env.cfg.observation_space == 45
    assert env._get_observations()["policy"].shape == (2, 45)
    torch.testing.assert_close(env._get_rewards(), torch.tensor([0., -2.]))
    env.root_velocity[:, 0] = .4
    assert .018 < env._get_rewards()[0].item() < .020
