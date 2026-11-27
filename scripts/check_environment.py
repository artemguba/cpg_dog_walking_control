"""Inspect the existing Ubuntu runtime before starting Go2 experiments."""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys


def inspect_environment(isaaclab):
    report = {"python": sys.executable, "isaaclab_root": str(isaaclab), "versions": {}, "issues": []}
    for package in ("isaaclab", "isaacsim", "rsl-rl-lib", "torch", "skrl"):
        try:
            report["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["versions"][package] = None
    if not (isaaclab / "isaaclab.sh").is_file():
        report["issues"].append(f"Isaac Lab launcher not found at {isaaclab / 'isaaclab.sh'}. Set ISAACLAB_ROOT.")
    modules = ("isaaclab", "isaaclab_tasks", "isaaclab_rl", "isaacsim", "rsl_rl", "torch")
    available = {name: importlib.util.find_spec(name) is not None for name in modules}
    if available["isaaclab"]:
        report["isaaclab_module"] = importlib.util.find_spec("isaaclab").origin
    if report["versions"]["rsl-rl-lib"] is None:
        report["issues"].append(
            "rsl-rl-lib package metadata is missing. Run launch_lab_rl.py --print-rsl-requirement "
            "to obtain the version required by the selected Lab."
        )
    for name, present in available.items():
        if not present:
            report["issues"].append(f"Python module {name} is unavailable in this environment.")
    if available["torch"]:
        import torch

        report["cuda_available"] = torch.cuda.is_available()
        if report["cuda_available"]:
            report["gpu"] = torch.cuda.get_device_name(0)
        else:
            report["issues"].append("CUDA is unavailable to this Python. The sweep defaults to device cuda:0.")
    if available["isaaclab_tasks"] and available["isaaclab_rl"]:
        try:
            from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

            report["required_interfaces_available"] = all(callable(item) for item in (
                add_launcher_args, launch_simulation, setup_preset_cli,
                RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg,
            ))
            if not report["required_interfaces_available"]:
                report["issues"].append("A required Isaac Lab interface is unavailable.")
        except Exception as error:
            report["required_interfaces_available"] = False
            report["issues"].append(f"Importing the required Isaac Lab interfaces failed: {error!r}")
    report["ready_for_sweep_startup"] = not report["issues"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaaclab", type=Path, default=Path("/home/guba_av/IsaacLab"))
    parser.add_argument("--output", type=Path, default=Path("results/environment.json"))
    args = parser.parse_args()
    report = inspect_environment(args.isaaclab)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ready_for_sweep_startup"] else 1


if __name__ == "__main__":
    sys.exit(main())
