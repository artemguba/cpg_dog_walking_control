from pathlib import Path
import importlib.metadata
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.launch_lab_rl import check_rsl_dependency, installed_isaaclab_root, main, required_rsl_requirement


class RslDependencyTests(unittest.TestCase):
    def test_reads_requirement_without_running_script(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            launcher = Path(directory) / "train.py"
            launcher.write_text(
                'raise RuntimeError("Must not execute")\nRSL_RL_VERSION = "3.0.1"\n', encoding="utf-8"
            )
            self.assertEqual(required_rsl_requirement(launcher), "rsl-rl-lib==3.0.1")
            launcher.write_text('RSL_RL_VERSION: str = "5.0.1"\n', encoding="utf-8")
            self.assertEqual(required_rsl_requirement(launcher), "rsl-rl-lib==5.0.1")

    def test_missing_metadata_exits_before_isaac_launcher(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            launcher = Path(directory) / "scripts/reinforcement_learning/rsl_rl/train.py"
            launcher.parent.mkdir(parents=True)
            launcher.write_text(
                'raise AssertionError("Isaac launcher executed")\nRSL_RL_VERSION = "3.0.1"\n', encoding="utf-8"
            )
            with patch("scripts.launch_lab_rl.installed_isaaclab_root", return_value=None), patch(
                "sys.argv", ["launch_lab_rl.py", "--isaaclab", directory]
            ), patch(
                "importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError
            ), self.assertRaises(SystemExit) as error:
                main()
            self.assertIn("rsl-rl-lib==3.0.1", str(error.exception))

    def test_version_guard(self):
        with patch("importlib.metadata.version", return_value="2.3.1"), self.assertRaises(SystemExit):
            check_rsl_dependency("rsl-rl-lib==3.0.1")
        with patch("importlib.metadata.version", return_value="3.0.1"):
            check_rsl_dependency("rsl-rl-lib==3.0.1")

    def test_finds_loaded_checkout(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            module = root / "source/isaaclab/isaaclab/__init__.py"
            module.parent.mkdir(parents=True)
            module.write_text("", encoding="utf-8")
            (root / "isaaclab.sh").touch()
            launcher = root / "scripts/reinforcement_learning/rsl_rl/train.py"
            launcher.parent.mkdir(parents=True)
            launcher.touch()
            with patch("importlib.util.find_spec", return_value=SimpleNamespace(origin=str(module))):
                self.assertEqual(installed_isaaclab_root(), root)

    def test_mixed_checkouts_are_rejected_before_execution(self):
        with patch("scripts.launch_lab_rl.installed_isaaclab_root", return_value=Path.cwd()), patch(
            "sys.argv", ["launch_lab_rl.py", "--isaaclab", str(Path.cwd() / "other_lab")]
        ), self.assertRaises(SystemExit) as error:
            main()
        self.assertIn("this Python loads", str(error.exception))
