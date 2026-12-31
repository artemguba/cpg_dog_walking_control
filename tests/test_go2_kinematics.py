"""Go2 geometry tests independent of the controller's FK/IK round trip."""
from types import SimpleNamespace
import sys
from unittest.mock import patch

import pytest
import torch

from modules.cpg import CPG, CPGCfg
from modules.multiclock_cpg import MultiClockCPG
from modules.reflex import Reflex, ReflexCfg
from modules.tonic_locomotion import verify_go2_kinematics
from modules.training_capture import controller_snapshot
from scripts.render_go2_showcase import configure_controller
from scripts.run_go2_hg_sweep import verify_training_clocks
from test_isaac_adapter_static import CFG_NAMESPACE, ENV_NAMESPACE, Env, config
from test_training_capture import fake_environment


def go2():
    cfg = config(cpg_config=CPGCfg(), events=SimpleNamespace(),
                 robot=SimpleNamespace(prim_path="/Robot"))
    asset = SimpleNamespace(replace=lambda **kwargs: SimpleNamespace(**kwargs))
    module = SimpleNamespace(UNITREE_GO2_CFG=asset)
    with patch.dict(sys.modules, {"isaaclab_assets.robots.unitree": module}):
        CFG_NAMESPACE["configure_experimental_go2"](cfg)
    return cfg.cpg_config


def physical_feet(angles):
    # Independent serial chain. Rotate each link about its own local axis.
    def rotation(q, axis):
        c, s = torch.cos(q), torch.sin(q)
        o, i = torch.zeros_like(q), torch.ones_like(q)
        elements = (i, o, o, o, c, -s, o, s, c) if axis == 'x' else (c, o, s, o, i, o, -s, o, c)
        return torch.stack(elements, -1).reshape(*q.shape, 3, 3)

    hip, thigh, calf = angles.unbind(-1)
    lateral = angles.new_zeros(4, 3, 1)
    lateral[:, 1, 0] = angles.new_tensor([.0955, -.0955, .0955, -.0955])
    down = angles.new_tensor([[0.], [0.], [-.213]])
    return (rotation(hip, 'x') @ (lateral + rotation(thigh, 'y') @
                                   (down + rotation(calf, 'y') @ down))).squeeze(-1)


@pytest.mark.parametrize('cls', [CPG, MultiClockCPG])
def test_go2_and_legacy_offsets_are_independent(cls):
    for cfg, left in [(go2(), .0955), (CPGCfg(), -.0838)]:
        cpg = cls(config=cfg)
        cpg._r.fill_(1.5)
        cpg._robot_height.fill_(.30)
        feet = cpg.map_foot_positions(torch.zeros(1, 12))
        torch.testing.assert_close(feet[0, :, 1], torch.tensor([left, -left, left, -left]))
        joints = cpg.compute_inverse_kinematics(feet)
        torch.testing.assert_close(joints[:, :, 0], torch.zeros(1, 4), rtol=0, atol=3e-7)
        torch.testing.assert_close(cpg.compute_forward_kinematics(joints), feet)


def test_asymmetric_poses_against_physical_link_chain():
    cpg = MultiClockCPG(config=go2())
    gen = torch.Generator().manual_seed(7)
    a = torch.rand(256, 4, 3, generator=gen, dtype=torch.float64)
    a = a * a.new_tensor([.9, .8, 1.]) + a.new_tensor([-.45, .45, -2.])
    measured = physical_feet(a)
    torch.testing.assert_close(cpg.compute_forward_kinematics(a), measured, rtol=0, atol=1e-12)
    torch.testing.assert_close(cpg.compute_inverse_kinematics(measured), a, rtol=0, atol=1e-12)


def test_tonic_nonzero_lateral_actions_and_reflex_in_articulation_order():
    cfg = config(cpg_backend="izh", cpg_fixed_current=5., cpg_config=go2(),
                 enable_reflex_network=True, reflex_config=ReflexCfg(),
                 hold_standing_until_cpg_valid=True, motor_update_period_s=.001)
    with patch.dict(ENV_NAMESPACE, {"MultiClockCPG": MultiClockCPG, "Reflex": Reflex}):
        env = Env(cfg)
    # Force phase zero and settled radii to isolate the action/kinematics mapping.
    actions = torch.zeros(2, 20)
    actions[:, 4:8] = torch.tensor([[.4, .4, .4, .4], [-.4, .4, .4, -.4]])
    actions[1, 8::3] = torch.tensor([.1, -.2, .3, -.4])
    env._pre_physics_step(actions)
    env.cpg._r.copy_(env.cpg._mu)
    env.cpg._theta.zero_()
    env.cpg.phase_valid.fill_(True)
    env.cpg._robot_height.fill_(.30)
    env._apply_action()
    assert env._command_valid.all() and env._reflex_correction[1].abs().max() > 0
    target = torch.zeros(2, 4, 3)
    target[:, :, 1] = torch.tensor([.0955, -.0955, .0955, -.0955]) + .075 * actions[:, 4:8]
    target[:, :, 2] = -.30
    torch.testing.assert_close(env._foot_position_targets, target, atol=1e-7, rtol=0)
    published = env._robot.published[-1][:, env._cpg_joint_indices].reshape(2, 3, 4).transpose(1, 2)
    torch.testing.assert_close(physical_feet(published - env._reflex_correction), target, atol=2e-7, rtol=0)
    assert (published[0, :, 0] > 0).all()


def test_live_check_preserves_state_and_rejects_mirrored_coordinates():
    cpg = MultiClockCPG(config=go2())
    cpg.reset([0])
    q = torch.tensor([[[.1, .8, -1.7], [-.12, .7, -1.8], [.16, .9, -1.6], [-.2, 1., -1.5]]])
    hips = torch.tensor([[.1934, .0465, 0.], [.1934, -.0465, 0.],
                         [-.1934, .0465, 0.], [-.1934, -.0465, 0.]])
    pos = torch.tensor([[6., -8., .30]])
    x, y, z = (hips + physical_feet(q)).unbind(-1)
    foot_ids = [2, 1, 4, 3]
    joint_ids = list(reversed(range(12)))
    data = SimpleNamespace(root_pos_w=pos, root_quat_w=torch.tensor([[0., 0., 2**-.5, 2**-.5]]),
                           joint_pos=q.transpose(1, 2).reshape(1, 12).flip(1), body_pos_w=torch.zeros(1, 5, 3))
    data.body_pos_w[:, foot_ids] = pos[:, None] + torch.stack((-y, x, z), -1)
    before = cpg.get_cpg_states()
    verify_go2_kinematics(cpg, data, joint_ids, foot_ids)
    torch.testing.assert_close(before, cpg.get_cpg_states(), atol=0, rtol=0)
    assert not cpg.clock.ticks.any()
    with pytest.raises(RuntimeError, match="geometry mismatch"):
        verify_go2_kinematics(cpg, data, joint_ids, [1, 2, 3, 4])
    cpg._hip_y_signs.neg_()
    with pytest.raises(RuntimeError, match="geometry mismatch"):
        verify_go2_kinematics(cpg, data, joint_ids, foot_ids)


def test_go2_checkpoint_and_manifest_cannot_silently_change_geometry(tmp_path):
    env = fake_environment()
    env.cfg.cpg_config = go2()
    saved = controller_snapshot(env)
    assert saved["cpg_design"]["hip_y_left_sign"] == 1
    configure_controller(env.cfg, saved)
    del saved["cpg_design"]["hip_y_left_sign"]
    with pytest.raises(ValueError, match="hip_y_left_sign"):
        configure_controller(env.cfg, saved)

    job = {"checkpoint": str(tmp_path / "model.pt")}
    sidecar = tmp_path / "params" / "env.yaml"
    sidecar.parent.mkdir()
    for line in ("hip_length: 0.0955", "hip_y_left_sign: -1"):
        sidecar.write_text("cpg_config:\n  " + line + "\n")
        with pytest.raises(ValueError, match="hip_y_left_sign"):
            verify_training_clocks(env.cfg, job)
    sidecar.write_text("cpg_config:\n  hip_y_left_sign: 1\n")
    verify_training_clocks(env.cfg, job)
