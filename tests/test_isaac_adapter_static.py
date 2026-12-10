"""Execute adapter methods against a fake plant; no Isaac runtime is implied."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import ast
import math
import sys
import unittest
from unittest.mock import patch
import torch
from modules.lab_compat import as_torch
from modules.cpg import CPGCfg
from modules.izh_neurons import IzhConfig


TASKS = Path(__file__).resolve().parents[1] / "exts/cpg/cpg/tasks/cpg"


def load_definitions(filename, namespace):
    tree = ast.parse((TASKS / filename).read_text(encoding="utf-8"))
    # Real method bodies are exercised; only Isaac imports/decorators are omitted.
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    for node in tree.body:
        node.decorator_list = []
    exec(compile(tree, str(TASKS / filename), "exec"), namespace)
    return namespace


class FakeCPG:
    def __init__(self, num_envs, device, **kwargs):
        self.time = torch.zeros(num_envs, device=device)
        self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.events = []
        self.cfg = kwargs.get("config") or CPGCfg()
        if kwargs.get("backend") == "izh":
            self._izh = SimpleNamespace(cfg=IzhConfig(), numerical_failure=torch.zeros(num_envs, dtype=torch.bool))

    def reset(self, env_ids):
        self.time[env_ids] = 0
        self.valid[env_ids] = False

    def latch_actions(self, actions):
        self.actions = actions.clone()

    def advance(self, duration):
        self.events.append(("advance", duration))
        self.time += duration

    def foot_positions(self):
        return self.time[:, None, None] + torch.arange(12).reshape(1, 4, 3).float()

    def compute_inverse_kinematics(self, feet):
        return feet.clone()

    def compute_forward_kinematics(self, joints):
        return joints.clone()


class FakeRobot:
    def __init__(self, n):
        names = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
        self.joint_names = list(reversed(names))
        self.data = SimpleNamespace(default_joint_pos=torch.zeros(n, 12))
        self._ALL_INDICES = torch.arange(n)
        self.published = []

    def set_joint_position_target(self, targets):
        self.published.append(targets.clone())

    def find_bodies(self, pattern):
        leg=pattern.removeprefix("^").split("_")[0]
        return [1+["FL","FR","RL","RR"].index(leg)], [leg+"_foot"]


class FakeReflex:
    def __init__(self, n=None, num_envs=None, **kwargs):
        n = n if n is not None else num_envs
        self.n = n
        self.calls = 0

    def get_adjustments(self, actions):
        self.calls += 1
        self.last_actions = actions.clone()
        return torch.full((self.n, 4, 3), .125)


class FakeBase:
    def __init__(self, cfg, render_mode, **kwargs):
        self.cfg = cfg
        self.num_envs = 2
        self.device = "cpu"
        self.physics_dt = cfg.sim.dt
        self._physics_handles_decimation = getattr(cfg, "internal_decimation", False)
        self._robot = FakeRobot(self.num_envs)
        self._contact_sensor = self._robot
        # The published CPG base creates its processed action buffer only in
        # _pre_physics_step. Do not hide constructor/reset bugs in the adapter.
        self._foot_position_targets = torch.zeros(self.num_envs, 4, 3)
        self._joint_position_targets = torch.zeros(self.num_envs, 4, 3)
        self.reflex = FakeReflex(self.num_envs)
        self.extras = {}

    def _reset_idx(self, env_ids):
        self.cpg.reset(env_ids)

    def _get_observations(self):
        return {"policy": self.cpg.time.clone()}


CFG_NAMESPACE = load_definitions("cpg_multiclock_env_cfg.py", {
    "math": math,
    "deepcopy": deepcopy,
    "CPGUnitreeA1FlatEnvCfg": object,
    "CPGUnitreeA1RoughEnvCfg": object,
    "CPGUnitreeA1StairsEnvCfg": object,
})
ENV_NAMESPACE = load_definitions("cpg_multiclock_env.py", {
    "math": math,
    "torch": torch,
    "as_torch": as_torch,
    "MultiClockCPG": FakeCPG,
    "Reflex": FakeReflex,
    "CPGUnitreeA1Env": FakeBase,
    "configure_multiclock_spaces": CFG_NAMESPACE["configure_multiclock_spaces"],
})
Env = ENV_NAMESPACE["MultiClockCPGUnitreeA1Env"]


def config(**kwargs):
    values = dict(
        sim=SimpleNamespace(dt=.001), decimation=2, action_scale=.5,
        cpg_config=None, neural_h_s=.0001, spike_g_s=.0008,
        cpg_backend="phase", cpg_topology="ring", cpg_coupling_strength=None,
        cpg_izh_config=None, motor_update_period_s=.002,
        reflex_h_s=.001,
        hold_standing_until_cpg_valid=False,
        enable_reflex_network=False, enable_exteroception=False,
        observe_cpg_design_parameters=True,
        reflex_config=SimpleNamespace(joint_pos_correction_mode=True),
        height_scanner=SimpleNamespace(pattern_cfg=SimpleNamespace(size=(.9,.6),resolution=.1)),
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


class AdapterTests(unittest.TestCase):
    def test_tonic_controller_has_no_policy_drive_actions_and_keeps_reflex_slots(self):
        env = Env(config(cpg_backend="izh", cpg_fixed_current=5., enable_reflex_network=True))
        self.assertEqual((env.cfg.action_space, env.cfg.observation_space), (20, 88))
        actions = torch.arange(40, dtype=torch.float32).reshape(2, 20) / 100
        env._pre_physics_step(actions)
        torch.testing.assert_close(env.cpg.actions[:, :8], actions[:, :8] * .5)
        torch.testing.assert_close(env.cpg.actions[:, 8:], torch.zeros(2, 4), atol=1e-10, rtol=0)
        torch.testing.assert_close(env.reflex.last_actions, actions[:, 8:] * .5)
        torch.testing.assert_close(env._actions, actions)
        env._apply_action();env._apply_action()
        env._pre_physics_step(torch.full((2, 20), -100.))
        torch.testing.assert_close(env.cpg.actions[:, 8:], torch.zeros(2, 4), atol=1e-10, rtol=0)

    def test_fixed_current_requires_izh_and_changes_spaces_only_for_that_mode(self):
        for bad in (-1., 0., float("nan")):
            with self.assertRaises(ValueError):
                CFG_NAMESPACE["configure_multiclock_spaces"](config(cpg_backend="izh", cpg_fixed_current=bad))
        with self.assertRaises(ValueError):
            CFG_NAMESPACE["configure_multiclock_spaces"](config(cpg_fixed_current=5.))
        cfg = config(cpg_backend="izh", cpg_fixed_current=5., enable_reflex_network=False)
        CFG_NAMESPACE["configure_multiclock_spaces"](cfg)
        self.assertEqual((cfg.action_space, cfg.observation_space), (8, 76))

    def test_first_reset_and_standing_target_before_any_policy_action(self):
        class StandingRobot(FakeRobot):
            def __init__(self, n):
                super().__init__(n)
                self.data.default_joint_pos.copy_(torch.arange(n * 12).reshape(n, 12) * .01)

        with patch(__name__ + ".FakeRobot", StandingRobot):
            env = Env(config(hold_standing_until_cpg_valid=True))
        default_pose = env._robot.data.default_joint_pos.clone()
        torch.testing.assert_close(env._processed_actions, default_pose)
        self.assertNotEqual(env._processed_actions.data_ptr(), env._robot.data.default_joint_pos.data_ptr())
        env._processed_actions[0, 0] = -10
        torch.testing.assert_close(env._robot.data.default_joint_pos, default_pose)

        env._reset_idx(None)
        self.assertFalse(hasattr(env.cpg, "actions"))
        torch.testing.assert_close(env._processed_actions, default_pose)
        env._apply_action()
        torch.testing.assert_close(env._robot.published[-1], default_pose)
        self.assertFalse(bool(env._command_valid.any()))

    def test_first_partial_reset_preserves_other_held_targets(self):
        env = Env(config())
        env._processed_actions[0] = 7
        env._processed_actions[1] = -4
        env._reset_idx(torch.tensor([1]))
        torch.testing.assert_close(env._processed_actions[0], torch.full((12,), 7.))
        torch.testing.assert_close(env._processed_actions[1], env._robot.data.default_joint_pos[1])
        self.assertFalse(hasattr(env.cpg, "actions"))

    def test_target_is_current_not_future_and_motor_hold(self):
        env = Env(config())
        env._pre_physics_step(torch.zeros(2,12))
        self.assertEqual(env.cpg.time.tolist(), [0.,0.])
        env._apply_action()
        first = env._robot.published[-1].clone()
        expected = torch.arange(12).reshape(4,3).permute(1,0).reshape(12).flip(0).float()
        torch.testing.assert_close(first[0], expected)
        env._apply_action()
        torch.testing.assert_close(env._robot.published[-1],first)
        env._pre_physics_step(torch.zeros(2,12))
        env._apply_action()
        torch.testing.assert_close(env._robot.published[-1], first+.002)
        self.assertEqual(env._previous_policy_apply_count,2)

    def test_subset_reset_does_not_reset_other_clock_and_updates_held_target(self):
        env = Env(config(motor_update_period_s=.004))
        env._pre_physics_step(torch.zeros(2,12))
        env._apply_action();env._apply_action()
        previous = env._robot.published[-1][0].clone()
        env._reset_idx(torch.tensor([1]))
        self.assertAlmostEqual(float(env.cpg.time[0]),.002,places=7)
        self.assertEqual(float(env.cpg.time[1]),0)
        env._apply_action()
        torch.testing.assert_close(env._robot.published[-1][0],previous)
        self.assertTrue(torch.isfinite(env._robot.published[-1][1]).all())
        reset_target=env._robot.published[-1][1].clone()
        for _ in range(3):
            env._apply_action()
            torch.testing.assert_close(env._robot.published[-1][1],reset_target)
        env._apply_action()
        torch.testing.assert_close(env._robot.published[-1][1],reset_target+.004)

    def test_backend_and_actual_callback_guards(self):
        with self.assertRaisesRegex(RuntimeError,"internally"):
            Env(config(internal_decimation=True))
        env=Env(config())
        env._pre_physics_step(torch.zeros(2,12));env._apply_action()
        with self.assertRaisesRegex(RuntimeError,"did not match"):
            env._pre_physics_step(torch.zeros(2,12))
        with self.assertRaisesRegex(ValueError,"integer multiple"):
            Env(config(motor_update_period_s=.0015))

    def test_reflex_policy_rate_and_invalid_startup_are_visible(self):
        env=Env(config(enable_reflex_network=True))
        env._pre_physics_step(torch.zeros(2,24))
        self.assertEqual(env.reflex.calls,1)
        env._apply_action();env._apply_action()
        self.assertEqual(env.reflex.calls,1)
        env._get_observations()
        self.assertEqual(float(env.extras["log"]["CPG/readout_valid_fraction"]),0.)
        env.cpg.valid[1]=True;env._get_observations()
        self.assertEqual(float(env.extras["log"]["CPG/readout_valid_fraction"]),.5)

    def test_entire_policy_actions_validated_before_latch_or_reflex(self):
        env=Env(config(enable_reflex_network=True))
        bad=torch.zeros(2,24);bad[1,20]=float("nan")
        with self.assertRaisesRegex(ValueError,"finite"):
            env._pre_physics_step(bad)
        self.assertFalse(hasattr(env.cpg,"actions"))
        self.assertEqual(env.reflex.calls,0)
        self.assertIsNone(env._applies_since_policy)
        with self.assertRaisesRegex(ValueError,"shaped"):
            env._pre_physics_step(torch.zeros(2,12))
        self.assertFalse(hasattr(env.cpg,"actions"))

    def test_nonfinite_joint_target_rejected_before_publish(self):
        env=Env(config(hold_standing_until_cpg_valid=False))
        env._pre_physics_step(torch.zeros(2,12))
        env.cpg.time[0]=float("nan")
        with self.assertRaisesRegex(FloatingPointError,"before publishing"):
            env._apply_action()
        self.assertEqual(env._robot.published,[])
        self.assertEqual(env.cpg.events,[])
        self.assertTrue(torch.isfinite(env._processed_actions).all())

    def test_invalid_neural_readout_holds_explicit_asset_standing_pose(self):
        env=Env(config(hold_standing_until_cpg_valid=True,motor_update_period_s=.001))
        env._pre_physics_step(torch.zeros(2,12));env._apply_action()
        torch.testing.assert_close(env._robot.published[-1],env._robot.data.default_joint_pos)
        env.cpg.valid[0]=True;env._apply_action()
        self.assertFalse(torch.equal(env._robot.published[-1][0],env._robot.data.default_joint_pos[0]))
        torch.testing.assert_close(env._robot.published[-1][1],env._robot.data.default_joint_pos[1])

    def test_ablation_spaces_follow_flags_and_height_grid(self):
        cfg=config(enable_reflex_network=True,enable_exteroception=True)
        CFG_NAMESPACE["configure_multiclock_spaces"](cfg)
        self.assertEqual((cfg.action_space,cfg.observation_space,cfg.state_space),(24,162,162))
        cfg.height_scanner.pattern_cfg.size=(1.6,1.)
        CFG_NAMESPACE["configure_multiclock_spaces"](cfg)
        self.assertEqual(cfg.observation_space,279)

    def test_go2_replaces_a1_gains_and_owns_geometry(self):
        class Asset:
            def __init__(self):
                self.actuators={"base_legs":SimpleNamespace(stiffness=25.,damping=.5)}
            def replace(self, **kwargs):
                out=deepcopy(self)
                for key,value in kwargs.items():setattr(out,key,value)
                return out
        cfg=config()
        old_geometry=SimpleNamespace(hip_length=.0838,thigh_length=.213,calf_length=.213)
        cfg.cpg_config=old_geometry
        cfg.robot=SimpleNamespace(prim_path="/World/envs/env_.*/Robot",actuators={"base_legs":SimpleNamespace(stiffness=100.,damping=2.)})
        cfg.events=SimpleNamespace(
            add_base_mass=SimpleNamespace(params={"asset_cfg":SimpleNamespace(body_names="trunk")}),
            base_external_force_torque=SimpleNamespace(params={"asset_cfg":SimpleNamespace(body_names="trunk")}),
        )
        with patch.dict(sys.modules,{"isaaclab_assets.robots.unitree":SimpleNamespace(UNITREE_GO2_CFG=Asset())}):
            CFG_NAMESPACE["configure_experimental_go2"](cfg)
        self.assertEqual(cfg.robot.actuators["base_legs"].stiffness,25.)
        self.assertEqual(cfg.robot.actuators["base_legs"].damping,.5)
        self.assertEqual(cfg.cpg_config.hip_length,.0955)
        self.assertEqual(old_geometry.hip_length,.0838)
        self.assertEqual(cfg.events.add_base_mass.params["asset_cfg"].body_names,"base")
        self.assertEqual(cfg.height_scanner.prim_path,"/World/envs/env_.*/Robot/base")


if __name__ == "__main__":
    unittest.main()
