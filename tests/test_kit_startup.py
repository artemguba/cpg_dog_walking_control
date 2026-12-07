"""Exercise startup ordering and ownership without an Isaac installation."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from modules.kit_startup import close_kit, is_cpg_task, kit_first
from scripts.launch_lab_rl import main as launch_main


class KitStartupTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.arguments = []
        events, arguments = self.events, self.arguments

        class FakeApp:
            def close(self, exit_code=0):
                events.append(("close", exit_code))

        class FakeAppLauncher:
            @staticmethod
            def add_app_launcher_args(parser):
                parser.add_argument("--viz")
                parser.add_argument("--device", default="cuda:0")
                parser.add_argument("--enable_cameras", action="store_true")

            def __init__(self, args):
                if any(item == "start" for item in events):
                    raise AssertionError("Kit was started twice")
                events.append("start")
                arguments.append(args)
                self.app = FakeApp()
                sys.argv = [sys.argv[0], "--kit-internal-token"]

        module = ModuleType("isaaclab.app")
        module.AppLauncher = FakeAppLauncher
        self.modules = {"isaaclab.app": module}

    def test_config_runs_after_one_kit_start_and_one_close(self):
        with patch.dict(sys.modules, self.modules), redirect_stdout(io.StringIO()):
            with kit_first(["--viz", "none", "--device", "cuda:1", "--num_envs", "8", "env.decimation=4"]):
                self.assertEqual(self.events, ["start"])
                self.events.append("config")
        self.assertEqual(self.events, ["start", "config", ("close", 0)])
        self.assertEqual(self.arguments[0].device, "cuda:1")
        self.assertEqual(self.arguments[0].viz, "none")

    def test_video_and_distributed_intent_is_known_before_start(self):
        with patch.dict(sys.modules, self.modules), redirect_stdout(io.StringIO()):
            with kit_first(["--video", "--distributed"]):
                self.assertTrue(self.arguments[0].enable_cameras)
                self.assertTrue(self.arguments[0].distributed)

    def test_preloaded_usd_fails_before_native_start(self):
        with patch.dict(sys.modules, {**self.modules, "pxr": ModuleType("pxr")}), self.assertRaisesRegex(
            RuntimeError, "OpenUSD was imported before"
        ):
            with kit_first([]):
                self.fail("Contaminated process was allowed to start Kit")
        self.assertEqual(self.events, [])

    def test_help_does_not_start_kit(self):
        with patch.dict(sys.modules, self.modules):
            with kit_first(["--help"]):
                self.events.append("help")
        self.assertEqual(self.events, ["help"])

    def test_python_failure_is_printed_and_preserves_exit_code(self):
        stderr = io.StringIO()
        with patch.dict(sys.modules, self.modules), redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            with self.assertRaisesRegex(ValueError, "bad config"):
                with kit_first([]):
                    raise ValueError("bad config")
        self.assertEqual(self.events, ["start", ("close", 1)])
        self.assertIn("ValueError: bad config", stderr.getvalue())

    def test_old_sim_error_disables_zero_exit_fast_shutdown(self):
        app = SimpleNamespace(config={"fast_shutdown": True})
        app.set_setting = lambda key, value: self.events.append((key, value))
        app.close = lambda: self.events.append("close")
        with redirect_stderr(io.StringIO()):
            close_kit(app, RuntimeError("failure"))
        self.assertFalse(app.config["fast_shutdown"])
        self.assertEqual(self.events, [("/app/fastShutdown", False), "close"])

    def test_only_cpg_tasks_are_automatically_bootstrapped(self):
        self.assertTrue(is_cpg_task(["--task=Izh-CPG-Flat-Unitree-Go2-v0"]))
        self.assertTrue(is_cpg_task(["--task", "MultiClock-CPG-Flat-Unitree-Go2-v0"]))
        self.assertFalse(is_cpg_task(["--task", "Isaac-Cartpole-v0"]))

    def test_real_wrapper_enters_kit_before_running_modern_launcher(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            target = Path(directory) / "scripts/reinforcement_learning/rsl_rl/train.py"
            target.parent.mkdir(parents=True)
            target.write_text('RSL_RL_VERSION="5.0.1"\n# --external_callback\n', encoding="utf-8")

            def run_target(*args, **kwargs):
                self.assertEqual(self.events, ["start"])
                self.assertIn("--external_callback", sys.argv)
                self.assertIn("env.neural_h_s=0.00005", sys.argv)
                self.events.append("training")

            with patch.dict(sys.modules, self.modules), patch(
                "scripts.launch_lab_rl.installed_isaaclab_root", return_value=None
            ), patch("importlib.metadata.version", return_value="5.0.1"), patch(
                "scripts.launch_lab_rl.runpy.run_path", side_effect=run_target
            ), patch.object(sys, "path", sys.path.copy()), patch.object(
                sys, "argv", ["launch_lab_rl.py", "--isaaclab", directory,
                              "--task", "Izh-CPG-Flat-Unitree-Go2-v0", "--viz", "none",
                              "env.neural_h_s=0.00005"]
            ), redirect_stdout(io.StringIO()):
                launch_main()
        self.assertEqual(self.events, ["start", "training", ("close", 0)])

    def test_training_capture_flag_is_consumed_before_official_launcher(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            target = Path(directory) / "scripts/reinforcement_learning/rsl_rl/train.py"
            target.parent.mkdir(parents=True)
            target.write_text('RSL_RL_VERSION="5.0.1"\n# --external_callback\n', encoding="utf-8")
            manifest = Path(directory) / "training.json"

            @contextmanager
            def capture(path):
                self.assertEqual(self.events, ["start"])
                self.assertEqual(path, manifest)
                self.events.append("capture")
                yield
                self.events.append("captured")

            def run_target(*args, **kwargs):
                self.assertEqual(self.events, ["start", "capture"])
                self.assertNotIn("--training-manifest", sys.argv)
                self.assertNotIn(str(manifest), sys.argv)

            with patch.dict(sys.modules, self.modules), patch(
                "scripts.launch_lab_rl.installed_isaaclab_root", return_value=None
            ), patch("importlib.metadata.version", return_value="5.0.1"), patch(
                "scripts.launch_lab_rl.runpy.run_path", side_effect=run_target
            ), patch("modules.training_capture.capture_training", side_effect=capture), patch.object(
                sys, "path", sys.path.copy()
            ), patch.object(sys, "argv", ["launch_lab_rl.py", "--isaaclab", directory,
                "--task", "Izh-CPG-Flat-Unitree-Go2-v0", "--training-manifest", str(manifest)]), redirect_stdout(io.StringIO()):
                launch_main()
        self.assertEqual(self.events, ["start", "capture", "captured", ("close", 0)])
