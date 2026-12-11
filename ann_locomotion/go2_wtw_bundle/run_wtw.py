#!/usr/bin/env python3
"""Launch the Go2 Walk These Ways core-method port with current Lab/skrl.

The WTW gait targets and reward composition are ported into the installed
Isaac Lab. This first port does not include the author's CSE/adaptation
module. No package installation or modification of upstream tasks occurs.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
from pathlib import Path
import runpy
import shlex
import sys


GAITS = ("trot", "pace", "bound", "pronk")
TRAIN_TASK = "Isaac-Velocity-Flat-Unitree-Go2-WTW-v0"
PLAY_TASK = "Isaac-Velocity-Flat-Unitree-Go2-WTW-Play-v0"
BUNDLE_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/play one Go2 policy with Walk These Ways gait commands. "
                    "Other arguments are forwarded to Isaac Lab's existing skrl script.",
        epilog="Example: ./isaaclab.sh -p go2_wtw_bundle/run_wtw.py train "
               "--num_envs 32 --max_iterations 10 --device cuda:0 --headless",
        allow_abbrev=False,
    )
    parser.add_argument("mode", choices=("train", "play", "check"))
    parser.add_argument(
        "--repo", type=Path, default=BUNDLE_ROOT.parent,
        help="IsaacLab3 directory; default: the directory containing this bundle",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gait", choices=GAITS, help="Keep one named gait command")
    group.add_argument("--gaits", default=",".join(GAITS), help="Unique comma-separated subset of gaits")
    parser.add_argument(
        "--frequency", type=float, nargs=2, default=(2.0, 3.0), metavar=("MIN", "MAX"),
        help="Step frequency command range, Hz (1..4)",
    )
    parser.add_argument(
        "--swing-height", type=float, nargs=2, default=(0.05, 0.12), metavar=("MIN", "MAX"),
        help="Foot swing-height command range, metres (0.02..0.35)",
    )
    parser.add_argument(
        "--speed", type=float, nargs=2, default=(0.5, 1.2), metavar=("MIN", "MAX"),
        help="Forward speed command range, metres/second (0.3..2)",
    )
    parser.add_argument(
        "--switch-seconds", type=float, default=10.0,
        help="Gait command interval in simulation seconds; training randomizes it by +/-20 percent",
    )
    parser.add_argument("--contact-log", type=Path, help="Play only: save env 0 contacts as CSV")
    parser.add_argument("--dry-run", action="store_true", help="Print configuration without starting simulation")
    return parser


def _check_range(parser, name, values, minimum, maximum):
    lo, hi = values
    if not all(math.isfinite(value) for value in values) or not minimum <= lo <= hi <= maximum:
        parser.error(f"{name} requires {minimum:g} <= MIN <= MAX <= {maximum:g}")


def prepare(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = build_parser()
    args, passthrough = parser.parse_known_args(argv)
    names = (args.gait,) if args.gait else tuple(name.strip().lower() for name in args.gaits.split(","))
    if not names or any(name not in GAITS for name in names) or len(names) != len(set(names)):
        parser.error("--gaits must be a nonempty, unique comma-separated subset of " + ",".join(GAITS))
    _check_range(parser, "--frequency", args.frequency, 1.0, 4.0)
    _check_range(parser, "--swing-height", args.swing_height, 0.02, 0.35)
    _check_range(parser, "--speed", args.speed, 0.3, 2.0)
    if not math.isfinite(args.switch_seconds) or args.switch_seconds < 2.0:
        parser.error("--switch-seconds must be finite and at least 2 seconds")
    if any(arg == "--task" or arg.startswith("--task=") for arg in passthrough):
        parser.error("The WTW task is selected automatically; omit --task")
    if args.contact_log is not None and args.mode != "play":
        parser.error("--contact-log is available in play mode only")
    if args.mode == "check" and passthrough:
        parser.error("check does not accept simulator arguments")
    args.gait_names = names
    args.repo = args.repo.expanduser().resolve()
    if args.contact_log is not None:
        args.contact_log = args.contact_log.expanduser().resolve()
        if args.contact_log.is_dir():
            parser.error("--contact-log must name a CSV file, not a directory")
    return args, passthrough


def configure(args: argparse.Namespace) -> None:
    os.environ["GO2_WTW_GAITS"] = ",".join(args.gait_names)
    os.environ["GO2_WTW_MODE"] = "fixed" if len(args.gait_names) == 1 else (
        "random" if args.mode == "train" else "cycle"
    )
    os.environ["GO2_WTW_INTERVAL"] = str(args.switch_seconds)
    os.environ["GO2_WTW_FREQ_MIN"] = str(args.frequency[0])
    os.environ["GO2_WTW_FREQ_MAX"] = str(args.frequency[1])
    os.environ["GO2_WTW_SWING_MIN"] = str(args.swing_height[0])
    os.environ["GO2_WTW_SWING_MAX"] = str(args.swing_height[1])
    os.environ["GO2_WTW_VX_MIN"] = str(args.speed[0])
    os.environ["GO2_WTW_VX_MAX"] = str(args.speed[1])
    os.environ["GO2_WTW_VERBOSE"] = "1" if args.mode == "play" else "0"
    if args.contact_log is not None:
        os.environ["GO2_WTW_CONTACT_LOG"] = str(args.contact_log)
    else:
        os.environ.pop("GO2_WTW_CONTACT_LOG", None)


def check_installation(repo: Path) -> None:
    """Print interpreter/package versions and run logic tests, without Sim."""
    print("Python:", sys.version.split()[0], sys.executable)
    for name in ("isaaclab", "isaacsim-core", "torch", "torchvision", "torchaudio", "skrl"):
        try:
            print(f"{name}: {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"{name}: not found in this interpreter")
    print("Isaac Lab entrypoint:", repo / "isaaclab.sh", "(found)" if (repo / "isaaclab.sh").is_file() else "(not found)")
    if sys.version_info[:2] != (3, 12):
        print("Simulation runs require the existing isaacsim6_gui Python 3.12 environment.")
    print("The following checks validate port logic; they do not start Isaac Sim.", flush=True)
    check_path = BUNDLE_ROOT / "self_check.py"
    original_argv = sys.argv
    try:
        sys.argv = [str(check_path)]
        runpy.run_path(str(check_path), run_name="__main__")
    finally:
        sys.argv = original_argv


def main(argv: list[str] | None = None) -> None:
    args, passthrough = prepare(sys.argv[1:] if argv is None else argv)
    configure(args)
    task = TRAIN_TASK if args.mode == "train" else PLAY_TASK
    script = args.repo / "scripts" / "reinforcement_learning" / "skrl" / f"{args.mode}.py"
    print(
        f"[GO2_WTW] {args.mode}; gaits={','.join(args.gait_names)}; mode={os.environ['GO2_WTW_MODE']}; "
        f"interval={args.switch_seconds:g}s; frequency={args.frequency[0]:g}..{args.frequency[1]:g} Hz; "
        f"height={args.swing_height[0]:g}..{args.swing_height[1]:g} m; "
        f"vx={args.speed[0]:g}..{args.speed[1]:g} m/s", flush=True,
    )
    print("[GO2_WTW] WTW locomotion-method port; the author's CSE/adaptation module is not included.", flush=True)
    if args.dry_run:
        print("Task:", "logic checks only" if args.mode == "check" else task)
        print("Script:", BUNDLE_ROOT / "self_check.py" if args.mode == "check" else script)
        if args.mode != "check":
            print("Arguments:", shlex.join(["--task", task, *passthrough]))
        if args.contact_log is not None:
            print("Contact log:", args.contact_log)
        return
    if args.mode == "check":
        check_installation(args.repo)
        return
    if not (args.repo / "isaaclab.sh").is_file() or not script.is_file():
        raise SystemExit(
            f"Cannot find Isaac Lab/skrl at {args.repo}. Extract this bundle inside IsaacLab3 "
            "or pass --repo /home/guba_av/IsaacLab3."
        )
    # Use the existing repo scripts and keep all new logs under its log root.
    os.chdir(args.repo)
    sys.path.insert(0, str(BUNDLE_ROOT))
    import isaaclab_tasks  # noqa: F401 -- installed standard task registration
    import go2_wtw  # noqa: F401 -- separate WTW task registration
    sys.argv = [str(script), "--task", task, *passthrough]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
