#!/usr/bin/env python3
"""CPU parity and state checks; does not validate Isaac Sim physics."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent


def assert_close(actual, expected, *, atol=1e-5, rtol=1e-5):
    # Avoid torch.testing importing distributed extensions inside a temporary
    # sys.modules patch; re-importing such extensions can register kernels twice.
    if actual.shape != expected.shape or not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"Tensor mismatch: actual={actual}, expected={expected}")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


package = types.ModuleType("_wtw_checks")
package.__path__ = [str(ROOT / "go2_wtw")]
sys.modules[package.__name__] = package
core = load("_wtw_checks.core", ROOT / "go2_wtw" / "core.py")
original = load("_original_wtw_checks", ROOT / "tests" / "upstream_reference.py")
agent_cfg = load("_wtw_agent_cfg_checks", ROOT / "go2_wtw" / "agent_cfg.py")
launcher = load("_wtw_launcher_checks", ROOT / "run_wtw.py")


class ParityChecks(unittest.TestCase):
    def test_exact_author_phase_clock_and_cdf(self):
        torch.manual_seed(4)
        for duty in (0.35, 0.5, 0.65):
            phase = torch.rand(128)
            parameters = torch.tensor([core.GAIT_PARAMETERS[n] for n in core.GAIT_NAMES]).repeat(32, 1)
            frequency = torch.rand(128) + 2
            ref = original.OriginalGait()
            ref.cfg = types.SimpleNamespace(
                env=types.SimpleNamespace(observe_gait_commands=True),
                commands=types.SimpleNamespace(pacing_offset=False, num_commands=15),
                rewards=types.SimpleNamespace(kappa_gait_probs=0.07))
            ref.dt, ref.gait_indices = 0.02, phase.clone()
            ref.commands = torch.zeros(128, 15)
            ref.commands[:, 4], ref.commands[:, 5:8], ref.commands[:, 8] = frequency, parameters, duty
            for name in ("clock_inputs", "doubletime_clock_inputs", "halftime_clock_inputs", "desired_contact_states"):
                setattr(ref, name, torch.zeros(128, 4))
            ref._step_contact_targets()
            actual = core.gait_targets(phase + frequency * 0.02, parameters, torch.full((128,), duty))
            assert_close(actual.raw_phase, ref.foot_indices, atol=1e-6, rtol=1e-5)
            assert_close(actual.clock, ref.clock_inputs, atol=2e-6, rtol=1e-5)
            assert_close(actual.desired_contact, ref.desired_contact_states, atol=1e-6, rtol=1e-5)

    def test_exact_author_force_velocity_and_clearance(self):
        torch.manual_seed(9)
        env = types.SimpleNamespace(num_envs=32, feet_indices=[0, 1, 2, 3])
        env.cfg = types.SimpleNamespace(rewards=types.SimpleNamespace(gait_force_sigma=100.0, gait_vel_sigma=10.0))
        env.contact_forces, env.foot_velocities = torch.randn(32, 4, 3) * 20, torch.randn(32, 4, 3)
        env.desired_contact_states, env.foot_indices = torch.rand(32, 4), torch.rand(32, 4)
        env.foot_positions, env.commands = torch.randn(32, 4, 3) * 0.1, torch.zeros(32, 15)
        env.commands[:, 9] = torch.rand(32) * 0.1 + 0.04
        ref = original.OriginalContactRewards()
        ref.env = env
        actual = core.contact_force_reward(env.contact_forces.norm(dim=-1), env.desired_contact_states)
        assert_close(actual, ref._reward_tracking_contacts_shaped_force())
        actual = core.contact_velocity_reward(env.foot_velocities.norm(dim=-1), env.desired_contact_states)
        assert_close(actual, ref._reward_tracking_contacts_shaped_vel())
        actual = core.clearance_penalty(env.foot_indices, env.desired_contact_states,
                                       env.foot_positions[:, :, 2], env.commands[:, 9])
        assert_close(actual, ref._reward_feet_clearance_cmd_linear())

    def test_gait_names_match_physical_pairs(self):
        p = torch.tensor([0.125])
        expected = {"trot": [0, 1, 1, 0], "pace": [0, 1, 0, 1],
                    "bound": [0, 0, 1, 1], "pronk": [1, 1, 1, 1]}
        for name, contacts in expected.items():
            target = core.gait_targets(p, torch.tensor([core.GAIT_PARAMETERS[name]]), torch.tensor([0.5]))
            self.assertEqual((target.raw_phase[0] < 0.5).int().tolist(), contacts)

    def test_nonlinear_reward_has_one_final_dt(self):
        positive, negative = torch.tensor([1.2, 0.8]), torch.tensor([-0.7, -2.0])
        for dt in (0.005, 0.02, 0.04):
            author = (positive * dt) * torch.exp((negative * dt) / 0.02)
            lab = core.aggregate_reward(positive, negative, dt) * dt
            assert_close(lab, author)

    def test_penalty_direction(self):
        desired = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        ideal_force, wrong_force = desired * 40, (1 - desired) * 40
        self.assertGreater(float(core.contact_force_reward(ideal_force, desired)),
                           float(core.contact_force_reward(wrong_force, desired)))
        ideal_speed, wrong_speed = (1 - desired) * 2, desired * 2
        self.assertGreater(float(core.contact_velocity_reward(ideal_speed, desired)),
                           float(core.contact_velocity_reward(wrong_speed, desired)))


def quat_apply_inverse_xyzw(q, v):
    vector, scalar = q[..., :3], q[..., 3:4]
    cross = 2 * torch.cross(-vector, v, dim=-1)
    return v + scalar * cross + torch.cross(-vector, cross, dim=-1)


def yaw_quat_xyzw(q):
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zeros = torch.zeros_like(yaw)
    return torch.stack((zeros, zeros, torch.sin(yaw / 2), torch.cos(yaw / 2)), dim=-1)


@contextmanager
def integration_stubs():
    class TermBase:
        def __init__(self, cfg, env):
            self.cfg, self._env = cfg, env
            self.num_envs, self.device = env.num_envs, env.device

    class CommandTerm(TermBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.metrics = {}
            self.time_left = torch.zeros(env.num_envs)
            self.command_counter = torch.zeros(env.num_envs, dtype=torch.long)

        def _resample(self, ids):
            self.time_left[ids] = torch.empty(len(ids)).uniform_(*self.cfg.resampling_time_range)
            self._resample_command(ids)
            self.command_counter[ids] += 1

        def reset(self, ids=None):
            ids = torch.arange(self.num_envs) if ids is None else ids
            extras = {name: value[ids].mean().item() for name, value in self.metrics.items()}
            for value in self.metrics.values():
                value[ids] = 0
            self.command_counter[ids] = 0
            self._resample(ids)
            return extras

        def compute(self, dt):
            self._update_metrics()
            self.time_left -= dt
            ids = (self.time_left <= 0).nonzero().flatten()
            if len(ids):
                self._resample(ids)
            self._update_command()

    class EntityCfg:
        def __init__(self, name, body_names=None, preserve_order=False):
            self.name, self.body_names, self.preserve_order = name, body_names, preserve_order
            self.body_ids = [0, 1, 2, 3]

        def resolve(self, scene):
            assert self.preserve_order

    @dataclass
    class CommandCfg:
        debug_vis: bool = False

    class JointAction:
        def process_actions(self, actions):
            self.raw = actions.clone()
            self.processed = self.raw * 0.25 + 0.5

    managers = types.ModuleType("isaaclab.managers")
    managers.CommandTerm, managers.CommandTermCfg = CommandTerm, CommandCfg
    managers.ManagerTermBase, managers.SceneEntityCfg = TermBase, EntityCfg
    config = types.ModuleType("isaaclab.utils.configclass")
    config.configclass = dataclass
    math_module = types.ModuleType("isaaclab.utils.math")
    math_module.quat_apply_inverse, math_module.yaw_quat = quat_apply_inverse_xyzw, yaw_quat_xyzw
    actions = types.ModuleType("isaaclab.envs.mdp.actions")
    actions.JointPositionAction = JointAction
    modules = {name: types.ModuleType(name) for name in (
        "isaaclab", "isaaclab.utils", "isaaclab.envs", "isaaclab.envs.mdp")}
    modules.update({"isaaclab.managers": managers, "isaaclab.utils.configclass": config,
                    "isaaclab.utils.math": math_module, "isaaclab.envs.mdp.actions": actions})
    with patch.dict(sys.modules, modules):
        mdp = load("_wtw_checks.mdp", ROOT / "go2_wtw" / "mdp.py")
        reward = load("_wtw_checks.rewards", ROOT / "go2_wtw" / "rewards.py")
        clipped_actions = load("_wtw_checks.actions", ROOT / "go2_wtw" / "actions.py")
        yield mdp, reward, clipped_actions, EntityCfg


class IntegrationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = integration_stubs()
        cls.mdp, cls.reward, cls.actions, cls.EntityCfg = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def make_env(self, gait="pace", mode="fixed"):
        proxy = lambda t: types.SimpleNamespace(torch=t)
        count = 4
        force = torch.zeros(count, 8, 3)
        position = torch.zeros(count, 4, 3)
        rootpos = torch.zeros(count, 3)
        rootpos[:, 2] = 0.30
        quat = torch.zeros(count, 4)
        quat[:, 3] = 1
        gravity = torch.zeros(count, 3)
        gravity[:, 2] = -1
        limits = torch.empty(count, 12, 2)
        limits[:, :, 0], limits[:, :, 1] = -2, 2
        data = types.SimpleNamespace(
            body_lin_vel_w=proxy(torch.zeros(count, 4, 3)), body_pos_w=proxy(position),
            root_pos_w=proxy(rootpos), root_quat_w=proxy(quat), root_lin_vel_b=proxy(torch.zeros(count, 3)),
            root_ang_vel_b=proxy(torch.zeros(count, 3)), projected_gravity_b=proxy(gravity),
            joint_pos=proxy(torch.zeros(count, 12)), default_joint_pos=proxy(torch.zeros(count, 12)),
            joint_vel=proxy(torch.zeros(count, 12)), joint_pos_target=proxy(torch.zeros(count, 12)),
            applied_torque=proxy(torch.zeros(count, 12)), soft_joint_pos_limits=proxy(limits))

        class Scene(dict):
            pass

        scene = Scene(robot=types.SimpleNamespace(data=data))
        scene.sensors = {"contact_forces": types.SimpleNamespace(data=types.SimpleNamespace(net_forces_w=proxy(force)))}
        scene.env_origins = torch.zeros(count, 3)
        policy = types.SimpleNamespace(enable_corruption=False)
        env = types.SimpleNamespace(
            num_envs=count, device="cpu", step_dt=0.02, scene=scene, common_step_counter=20,
            episode_length_buf=torch.ones(count, dtype=torch.long) * 20, max_episode_length=1000,
            reset_buf=torch.zeros(count, dtype=torch.bool),
            cfg=types.SimpleNamespace(observations=types.SimpleNamespace(policy=policy)),
            action_manager=types.SimpleNamespace(action=torch.zeros(count, 12), prev_action=torch.zeros(count, 12)))
        names = (gait,) if gait else core.GAIT_NAMES
        command = self.mdp.WTWCommand(self.mdp.WTWCommandCfg(gait_names=names, mode=mode), env)
        velocity = torch.zeros(count, 3)
        velocity[:, 0] = 0.8
        env.command_manager = types.SimpleNamespace(
            get_term=lambda _: command,
            get_command=lambda name: velocity if name == "base_velocity" else command.command)
        command.reset()
        return env, command, force

    def make_reward(self, env):
        sensor, asset, collision = self.EntityCfg("contact_forces"), self.EntityCfg("robot"), self.EntityCfg("contact_forces")
        collision.body_ids = [4, 5, 6, 7]
        params = dict(command_name="gait", sensor_cfg=sensor, asset_cfg=asset, collision_cfg=collision)
        return self.reward.WTWReward(types.SimpleNamespace(params=params), env), params

    def test_frame_is_author_ordered_70_and_clipped(self):
        env, command, _ = self.make_env()
        env.action_manager.action[:] = 11
        env.action_manager.prev_action[:] = -11
        frame = self.mdp.policy_frame(env)
        self.assertEqual(tuple(frame.shape), (4, 70))
        assert_close(frame[:, :3], env.scene["robot"].data.projected_gravity_b.torch)
        self.assertTrue((frame[:, 42:54] == 10).all())
        self.assertTrue((frame[:, 54:66] == -10).all())
        assert_close(frame[:, 66:], command.command[:, 6:10])
        self.assertAlmostEqual(float(frame[0, 3]), 1.6, places=6)
        env.scene["robot"].data.joint_vel.torch[:] = 10000
        self.assertTrue((self.mdp.policy_frame(env)[:, 30:42] == 100).all())

    def test_observation_noise_is_only_on_proprioception(self):
        env, _, _ = self.make_env()
        deterministic = self.mdp.policy_frame(env)
        env.cfg.observations.policy.enable_corruption = True
        noisy = self.mdp.policy_frame(env)
        diff = (noisy - deterministic).abs()
        self.assertTrue((diff[:, :3] <= 0.050001).all())
        self.assertTrue((diff[:, 18:30] <= 0.010001).all())
        self.assertTrue((diff[:, 30:42] <= 0.075001).all())
        self.assertTrue((diff[:, 3:18] == 0).all())
        self.assertTrue((diff[:, 42:] == 0).all())

    def test_action_clip_precedes_go2_scale(self):
        action = self.actions.ClippedJointPositionAction()
        action.process_actions(torch.tensor([[-12.0, 0.0, 12.0]]))
        assert_close(action.raw, torch.tensor([[-10.0, 0.0, 10.0]]))
        assert_close(action.processed, torch.tensor([[-2.0, 0.5, 3.0]]))

    def test_reset_is_independent_and_switch_preserves_phase(self):
        env, term, _ = self.make_env(None, "cycle")
        term.phase[:] = torch.tensor([0.1, 0.2, 0.3, 0.4])
        before = term.phase.clone()
        term.reset(torch.tensor([1]))
        assert_close(term.phase[[0, 2, 3]], before[[0, 2, 3]])
        self.assertEqual(float(term.phase[1]), 0)
        before = term.phase.clone()
        seen = []
        for name in core.GAIT_NAMES:
            term.set_gait(name)
            seen.append(int(term.gait_ids[0]))
            assert_close(term.phase, before)
        self.assertEqual(seen, [0, 1, 2, 3])

    def test_frequency_resampling_advances_old_interval_once(self):
        env, term, _ = self.make_env()
        term.phase[:] = 0.2
        term.frequency[:] = 2
        term.cfg.frequency_range = (3.0, 3.0)
        term.time_left[:] = 0.001
        target = term.reward_targets().raw_phase.clone()
        term.compute(0.02)
        assert_close(term.phase, torch.full((4,), 0.24))
        assert_close(term.frequency, torch.full((4,), 3.0))
        assert_close(term.foot_phases, target)

    def test_reward_ideal_contact_beats_wrong_and_counts_dt_once(self):
        env, term, force = self.make_env("trot")
        reward, params = self.make_reward(env)
        term.phase[:] = 0.1
        target = term.reward_targets()
        desired = target.desired_contact
        root = env.scene["robot"].data
        root.root_lin_vel_b.torch[:, 0] = 0.8
        xy = self.reward.raibert_targets(target.raw_phase, term.frequency,
                                        env.command_manager.get_command("base_velocity"),
                                        torch.full((4,), 0.3), torch.full((4,), 0.4))
        root.body_pos_w.torch[:, :, :2] = xy
        triangle = 1 - (1 - (target.raw_phase * 2 - 1).clamp(0, 1) * 2).abs()
        root.body_pos_w.torch[:, :, 2] = 0.02 + term.swing_height[:, None] * triangle
        force[:, :4, 2] = (target.raw_phase < 0.5) * 40
        good = reward(env, **params)
        parts = reward._last_components
        expected_step = env.step_dt * parts["positive_rate"] * torch.exp(
            env.step_dt * parts["negative_rate"] / 0.02)
        assert_close(good * env.step_dt, expected_step)
        force[:, :4, 2] = (target.raw_phase >= 0.5) * 40
        bad = reward(env, **params)
        self.assertTrue((good > bad).all())
        self.assertTrue(torch.isfinite(good).all())

    def test_reward_histories_reset_only_selected_robot(self):
        env, _, _ = self.make_env()
        reward, _ = self.make_reward(env)
        reward._previous_velocity[:] = 9
        reward._previous_target[:] = 8
        reward._last_contacts[:] = True
        reward.reset(torch.tensor([2]))
        self.assertTrue((reward._previous_velocity[2] == 0).all())
        self.assertTrue((reward._previous_velocity[[0, 1, 3]] == 9).all())
        self.assertTrue((reward._previous_target[[0, 1, 3]] == 8).all())
        self.assertFalse(reward._last_contacts[2].any())

    def test_raibert_foot_signs_and_xyzw_rotation(self):
        phase = torch.full((1, 4), 0.25)
        targets = self.reward.raibert_targets(phase, torch.tensor([2.0]), torch.zeros(1, 3),
                                             torch.tensor([0.3]), torch.tensor([0.4]))
        assert_close(targets[0], torch.tensor([[0.2, 0.15], [0.2, -0.15],
                                                           [-0.2, 0.15], [-0.2, -0.15]]))
        q = torch.tensor([[0.0, 0.0, 2**-0.5, 2**-0.5]])
        assert_close(quat_apply_inverse_xyzw(q, torch.tensor([[0.0, 1.0, 0.0]])),
                                   torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=0)

    def test_metrics_omit_reset_settling(self):
        env, term, force = self.make_env()
        env.episode_length_buf[:] = 0
        term._update_metrics()
        self.assertTrue((term._score_count == 0).all())
        env.episode_length_buf[:] = 100
        term.phase[:] = 0.1
        force[:, :4, 2] = (term.reward_targets().raw_phase < 0.5) * 40
        term._update_metrics()
        metrics = term.reset()
        self.assertAlmostEqual(metrics["contact_adherence_pace"], 1)


class ConfigurationChecks(unittest.TestCase):
    def test_action_factory_defers_implementation_import(self):
        name = "_wtw_lazy_import_checks"
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / "go2_wtw")]
        with patch.dict(sys.modules, {name: package}):
            factory = load(name + ".action_factory", ROOT / "go2_wtw" / "action_factory.py")
            self.assertNotIn(name + ".actions", sys.modules)
            action_module = types.ModuleType(name + ".actions")

            class RuntimeAction:
                def __init__(self, cfg, env):
                    self.cfg, self.env = cfg, env

            action_module.ClippedJointPositionAction = RuntimeAction
            sys.modules[name + ".actions"] = action_module
            cfg, env = object(), object()
            term = factory.clipped_joint_position_action(cfg, env)
            self.assertIsInstance(term, RuntimeAction)
            self.assertIs(term.cfg, cfg)
            self.assertIs(term.env, env)

    def test_ppo_settings_and_independent_configs(self):
        a, b = agent_cfg.skrl_ppo_cfg(), agent_cfg.skrl_ppo_cfg()
        self.assertEqual(a["agent"]["rollouts"], 24)
        self.assertEqual(a["agent"]["learning_epochs"], 5)
        self.assertEqual(a["agent"]["mini_batches"], 4)
        self.assertEqual(a["models"]["policy"]["network"][0]["layers"], [512, 256, 128])
        self.assertEqual(a["agent"]["experiment"]["directory"], "unitree_go2_wtw")
        a["models"]["policy"]["network"][0]["layers"][0] = 1
        self.assertEqual(b["models"]["policy"]["network"][0]["layers"][0], 512)

    def test_launcher_passes_simulator_arguments(self):
        args, remaining = launcher.prepare(["train", "--gaits", "trot,pace", "--frequency", "2", "3",
                                             "--num_envs", "32", "--headless"])
        self.assertEqual(args.gait_names, ("trot", "pace"))
        self.assertEqual(remaining, ["--num_envs", "32", "--headless"])
        with patch.dict("os.environ", {}, clear=True):
            launcher.configure(args)
            import os
            self.assertEqual(os.environ["GO2_WTW_GAITS"], "trot,pace")
            self.assertEqual(os.environ["GO2_WTW_MODE"], "random")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f"Passed {result.testsRun} CPU checks. Isaac Sim runtime and training still need the Ubuntu smoke run.")
