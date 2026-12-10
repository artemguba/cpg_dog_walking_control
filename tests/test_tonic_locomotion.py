"""Check the new forward objective without requiring Isaac or claiming learned gait."""
import math
from types import SimpleNamespace
from types import ModuleType
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from modules.tonic_locomotion import TONIC_GO2_TASK, tonic_reward_terms
from modules.cpg import CPGCfg
from modules.training_capture import controller_snapshot
from scripts.render_go2_showcase import manifest_task, configure_controller
from scripts.run_go2_showcase import training_command
from test_isaac_adapter_static import CFG_NAMESPACE, config
from test_training_capture import fake_environment


class TonicLocomotionTests(unittest.TestCase):
    def test_tonic_task_registration_is_separate_and_idempotent(self):
        gym = ModuleType("gymnasium");gym.registry = {}
        def register(id, **kwargs):
            self.assertNotIn(id, gym.registry)
            gym.registry[id] = kwargs
        gym.register = register
        path = Path(__file__).resolve().parents[1] / "exts/cpg/cpg/tasks/cpg/register_multiclock.py"
        namespace = {"__package__": "cpg.tasks.cpg"}
        with patch.dict(sys.modules, {"gymnasium": gym}):
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
            namespace["register_multiclock_tasks"]()
        self.assertEqual(len(gym.registry), 13)
        self.assertIn("cpg_tonic_env:TonicCPGUnitreeGo2Env", gym.registry[TONIC_GO2_TASK]["entry_point"])
        old = gym.registry["Izh-CPG-Flat-Unitree-Go2-v0"]
        self.assertIn("cpg_multiclock_env:MultiClockCPGUnitreeA1Env", old["entry_point"])

    def test_centred_tracking_prefers_forward_over_standing_and_reverse(self):
        command = torch.tensor([[.4, 0., 0.]]).repeat(3, 1)
        phase = torch.tensor([[4., 1., 1., 4.]]).repeat(3, 1)
        terms = tonic_reward_terms(command, torch.ones(3, 4, dtype=torch.bool), phase,
            torch.ones(3, 4, dtype=torch.bool), torch.zeros(3, dtype=torch.bool), dt=.02,
            linear_scale=2., yaw_scale=1., contact_scale=.3, fall_penalty=2.)
        speed = torch.tensor([.4, 0., -.4])
        inherited = (2 * torch.exp(-(speed - .4).square() / .25) + 1.) * .02
        reward = inherited + terms["standing_tracking_baseline"] + terms["phase_contact_match"]
        self.assertAlmostEqual(float(reward[1]), 0., places=7)
        self.assertGreater(float(reward[0]), float(reward[1]))
        self.assertGreater(float(reward[1]), float(reward[2]))

    def test_contact_matching_does_not_reward_all_feet_permanently_down(self):
        phase = torch.tensor([[4., 1., 1., 4.]]).repeat(3, 1)
        contacts = torch.tensor([[True, False, False, True], [True] * 4, [True, False, False, True]])
        valid = torch.ones(3, 4, dtype=torch.bool);valid[2, 0] = False
        reward = tonic_reward_terms(torch.zeros(3, 3), contacts, phase, valid, torch.zeros(3, dtype=torch.bool),
            dt=.02, linear_scale=2., yaw_scale=1., contact_scale=.3, fall_penalty=2.)["phase_contact_match"]
        torch.testing.assert_close(reward, torch.tensor([.006, 0., 0.]))

    def test_fall_cost_is_once_per_termination_not_scaled_by_physics_step(self):
        for dt in (.005, .02):
            result = tonic_reward_terms(torch.zeros(1, 3), torch.ones(1, 4, dtype=torch.bool),
                torch.zeros(1, 4), torch.ones(1, 4, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
                dt=dt, linear_scale=2., yaw_scale=1., contact_scale=.3, fall_penalty=2.)
            self.assertEqual(float(result["fall_penalty"][0]), -2.)

    def test_nominal_profile_owns_commands_events_and_noise_and_preserves_clocks(self):
        cfg = config(cpg_backend="izh", cpg_fixed_current=5.)
        cfg.contact_sensor = SimpleNamespace(update_period=.001)
        cfg.cpg_config = CPGCfg()
        cfg.commands = SimpleNamespace(lin_vel_x_ranges=(-.6, .6))
        cfg.events = SimpleNamespace(push_robot=object(), resample_commands=object(), add_base_mass=object(),
            scale_link_masses=object(), physics_material=SimpleNamespace(params={}),
            reset_base=SimpleNamespace(params={"pose_range": {"yaw": (-math.pi, math.pi)}}))
        cfg.observation_noises = SimpleNamespace(enable=True)
        original_command, original_events, original_noise = cfg.commands, cfg.events, cfg.observation_noises
        CFG_NAMESPACE["configure_tonic_go2_forward"](cfg)
        self.assertEqual((cfg.action_space, cfg.observation_space), (20, 88))
        self.assertEqual((cfg.neural_h_s, cfg.spike_g_s, cfg.sim.dt, cfg.decimation), (.00005, .0001, .005, 4))
        self.assertEqual(cfg.commands.lin_vel_x_ranges, (.4, .4))
        self.assertFalse(cfg.commands.sample_heading_tracking_envs)
        self.assertFalse(cfg.commands.sample_standing_still_envs)
        self.assertEqual(cfg.cpg_config.fixed_ground_clearance, .05)
        self.assertEqual(cfg.cpg_config.fixed_robot_height, .30)
        self.assertIsNone(cfg.events.push_robot)
        self.assertEqual(original_command.lin_vel_x_ranges, (-.6, .6))
        self.assertIsNotNone(original_events.push_robot)
        self.assertTrue(original_noise.enable)

    def test_new_task_roundtrips_fixed_drive_and_selects_a_distinct_task(self):
        source = fake_environment();source.cfg.cpg_fixed_current = 5.
        snapshot = controller_snapshot(source)
        self.assertEqual(manifest_task({"controller": snapshot}), TONIC_GO2_TASK)
        target = fake_environment().cfg
        configure_controller(target, snapshot)
        self.assertEqual(target.cpg_fixed_current, 5.)
        original = fake_environment()
        self.assertNotIn("cpg_fixed_current", controller_snapshot(original))
        self.assertEqual(manifest_task({"controller": controller_snapshot(original)}), "Izh-CPG-Flat-Unitree-Go2-v0")

    def test_profile_selects_a_separate_training_script_and_experiment(self):
        from pathlib import Path
        command = training_command({"profile": "tonic-forward", "num_envs": 256, "iterations": 200,
            "seed": 1, "device": "cuda:0"}, Path("new_job"))
        self.assertEqual(command[:2], ["bash", "scripts/train_go2_tonic.sh"])
        self.assertEqual(command[command.index("--run_name") + 1], "tonic_seed1")


if __name__ == "__main__":
    unittest.main()
