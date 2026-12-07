"""Check real checkpoint values at the logging/action/update boundaries."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from modules.cpg import CPGCfg
from modules.izh_neurons import IzhConfig
from modules.training_capture import capture_training, controller_snapshot, sha256
from scripts.render_go2_showcase import configure_controller


def fake_environment():
    cfg = SimpleNamespace(cpg_backend="izh", neural_h_s=.00005, spike_g_s=.0001,
                          cpg_topology="full", cpg_coupling_strength=.1, enable_reflex_network=True,
                          enable_exteroception=False, observe_cpg_design_parameters=True,
                          action_scale=.5, reflex_h_s=.001, motor_update_period_s=.005, decimation=4,
                          sim=SimpleNamespace(dt=.005), contact_sensor=SimpleNamespace(update_period=.005),
                          height_scanner=SimpleNamespace(update_period=.02), cpg_config=deepcopy(CPGCfg()))
    return SimpleNamespace(cfg=cfg, cpg=SimpleNamespace(_izh=SimpleNamespace(cfg=IzhConfig())))


class DummyAlgorithm:
    def __init__(self):
        self.weight = torch.tensor([2.])
        self.actions = 0

    def act(self, obs):
        self.actions += 1
        return self.weight * obs


class DummyRunner:
    def __init__(self, directory):
        self.env = fake_environment()
        self.alg = DummyAlgorithm()
        self.logger = SimpleNamespace(log_dir=str(directory))
        self.current_learning_iteration = 0
        self.fail = self.no_actions = False

    def save(self, path, infos=None):
        if not hasattr(self.logger, "writer"):
            raise RuntimeError("Logger was not initialized")
        torch.save({"weight": self.alg.weight.clone(), "actions": self.alg.actions,
                    "iter": self.current_learning_iteration, "infos": infos}, path)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self.logger.writer = True
        for iteration in range(num_learning_iterations):
            if not self.no_actions:
                self.alg.act(torch.ones(1))
            if self.fail:
                raise RuntimeError("training interrupted")
            self.alg.weight += 1
            self.current_learning_iteration = iteration
            self.save(str(Path(self.logger.log_dir) / f"model_{iteration}.pt"))


class TrainingCaptureTests(unittest.TestCase):
    def test_initial_is_before_first_action_and_model_zero_is_after_update(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            runner = DummyRunner(root)
            original_learn, original_act = DummyRunner.learn, runner.alg.act
            with capture_training(root / "training.json", DummyRunner):
                runner.learn(num_learning_iterations=3)
            initial = torch.load(root / "model_initial.pt", weights_only=False)
            zero = torch.load(root / "model_0.pt", weights_only=False)
            final = torch.load(root / "model_2.pt", weights_only=False)
            self.assertEqual((initial["weight"].item(), initial["actions"]), (2., 0))
            self.assertEqual((zero["weight"].item(), zero["actions"]), (3., 1))
            self.assertEqual(final["weight"].item(), 5.)
            state = json.loads((root / "training.json").read_text())
            self.assertEqual(state["completed_iterations"], 3)
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["initial_sha256"], sha256(root / "model_initial.pt"))
            self.assertEqual(Path(state["final_checkpoint"]), root / "model_2.pt")
            self.assertIs(DummyRunner.learn, original_learn)
            self.assertEqual(runner.alg.act, original_act)

    def test_interruption_restores_hooks_and_never_reports_completion(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            runner = DummyRunner(root)
            runner.fail = True
            original_learn, original_act = DummyRunner.learn, runner.alg.act
            with self.assertRaisesRegex(RuntimeError, "training interrupted"):
                with capture_training(root / "training.json", DummyRunner):
                    runner.learn(3)
            state = json.loads((root / "training.json").read_text())
            self.assertEqual(state["status"], "failed")
            self.assertNotIn("final_checkpoint", state)
            self.assertIs(DummyRunner.learn, original_learn)
            self.assertEqual(runner.alg.act, original_act)

    def test_no_actions_or_existing_manifest_cannot_be_a_before_after_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = DummyRunner(root)
            runner.no_actions = True
            with self.assertRaisesRegex(RuntimeError, "No policy action"):
                with capture_training(root / "training.json", DummyRunner):
                    runner.learn(1)
            with self.assertRaises(FileExistsError):
                with capture_training(root / "training.json", DummyRunner):
                    self.fail("An existing job was overwritten")

    def test_json_controller_roundtrip_preserves_clocks_and_neural_parameters(self):
        source = fake_environment()
        source.cfg.cpg_config.hip_length = .0955
        snapshot = json.loads(json.dumps(controller_snapshot(source)))
        target = fake_environment().cfg
        target.sim.dt, target.neural_h_s, target.spike_g_s = .001, .01, .02
        configure_controller(target, snapshot)
        actual = controller_snapshot(SimpleNamespace(cfg=target, cpg=SimpleNamespace(_izh=SimpleNamespace(cfg=target.cpg_izh_config))))
        self.assertEqual(json.loads(json.dumps(actual)), snapshot)
        self.assertIsNot(target.cpg_config, source.cfg.cpg_config)


if __name__ == "__main__":
    unittest.main()
