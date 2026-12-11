#!/usr/bin/env python3
"""Fine-tune the existing Isaac Lab v3.0.0-beta2 Go2 rough policy on small stairs.

Put this file in IsaacLab3, next to isaaclab.sh. It delegates to the installed
skrl scripts; only environment/configuration overrides are added. The policy
architecture, observation order and reward terms remain those of Go2 Rough.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import sys


BASE_RUN = "2026-10-23_13-30-00_ppo_torch"
EXPERIMENT = "unitree_go2_stairs_stage1"
NUMBERED_AGENT = re.compile(r"agent_(\d+)\.pt")


def numbered_checkpoint(run: Path) -> Path:
    candidates = []
    for path in (run / "checkpoints").glob("agent_*.pt"):
        match = NUMBERED_AGENT.fullmatch(path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No numbered agent_*.pt checkpoints in {run / 'checkpoints'}")
    return max(candidates, key=lambda item: item[0])[1]


def latest_stairs_checkpoint(repo: Path) -> Path:
    root = repo / "logs" / "skrl" / EXPERIMENT
    # Timestamp-prefixed run names sort in chronological order. Skip incomplete
    # runs that do not yet have a numbered checkpoint.
    for run in sorted(root.glob("*_ppo_torch*"), reverse=True):
        if run.is_dir():
            try:
                return numbered_checkpoint(run)
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f"No staircase checkpoint found in {root}. Train first, or pass --checkpoint.")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "play-up", "play-down"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint", type=Path, help="Explicit Go2 Rough/stairs skrl checkpoint")
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--max_iterations", type=int, help="Train only; default: 1500 additional PPO updates")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--viz", choices=("none", "kit"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-height", type=float, help="Play only, metres; default: 0.06")
    parser.add_argument("--dry-run", action="store_true", help="Print arguments without importing Isaac Lab")
    args = parser.parse_args(argv)
    args.repo = args.repo.expanduser().resolve()
    training = args.mode == "train"
    if args.num_envs is None:
        args.num_envs = 4096 if training else 4
    if args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args.max_iterations is not None and (not training or args.max_iterations < 1):
        parser.error("--max_iterations is available only for train and must be positive")
    if args.step_height is not None:
        if training:
            parser.error("--step-height is available only for playback")
        if not math.isfinite(args.step_height) or not 0.02 <= args.step_height <= 0.10:
            parser.error("--step-height must be between 0.02 and 0.10 metres")
    if args.viz is None:
        args.viz = "none" if training else "kit"
    return args


def build_overrides(args: argparse.Namespace) -> list[str]:
    training = args.mode == "train"
    # Robots spawn at the CENTRAL PLATFORM. Positive pyramids start on top
    # (outward movement = descent); inverted pyramids start at the bottom
    # (outward movement = ascent). Do not infer direction from the key names.
    if training:
        proportions = {
            "pyramid_stairs": 0.4,
            "pyramid_stairs_inv": 0.4,
            "boxes": 0.1,
            "random_rough": 0.1,
            "hf_pyramid_slope": 0.0,
            "hf_pyramid_slope_inv": 0.0,
        }
        heights = (0.02, 0.10)
    else:
        stair_key = "pyramid_stairs_inv" if args.mode == "play-up" else "pyramid_stairs"
        proportions = {name: float(name == stair_key) for name in (
            "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
            "hf_pyramid_slope", "hf_pyramid_slope_inv",
        )}
        height = args.step_height if args.step_height is not None else 0.06
        heights = (height, height)

    overrides = {
        "agent.agent.experiment.directory": EXPERIMENT,
        "env.scene.terrain.max_init_terrain_level": 0,
        "env.scene.terrain.terrain_generator.num_rows": 10 if training else 5,
        "env.scene.terrain.terrain_generator.num_cols": 20 if training else 5,
        "env.scene.terrain.terrain_generator.difficulty_range": (0.0, 1.0),
        "env.scene.terrain.terrain_generator.curriculum": training,
        "env.commands.base_velocity.heading_command": False,
        "env.commands.base_velocity.rel_heading_envs": 0.0,
        "env.commands.base_velocity.rel_standing_envs": 0.0,
        "env.commands.base_velocity.ranges.lin_vel_x": (0.3, 0.6) if training else (0.4, 0.4),
        "env.commands.base_velocity.ranges.lin_vel_y": (0.0, 0.0),
        "env.commands.base_velocity.ranges.ang_vel_z": (0.0, 0.0),
        "env.events.push_robot": None,
        "env.events.reset_base.params.pose_range.x": (-0.1, 0.1),
        "env.events.reset_base.params.pose_range.y": (-0.1, 0.1),
        "env.events.reset_base.params.pose_range.yaw": (-0.15, 0.15),
    }
    for key, proportion in proportions.items():
        overrides[f"env.scene.terrain.terrain_generator.sub_terrains.{key}.proportion"] = proportion
    for key in ("pyramid_stairs", "pyramid_stairs_inv"):
        prefix = f"env.scene.terrain.terrain_generator.sub_terrains.{key}"
        overrides[f"{prefix}.step_height_range"] = heights
        overrides[f"{prefix}.step_width"] = 0.35
    overrides["env.scene.terrain.terrain_generator.sub_terrains.boxes.grid_height_range"] = (0.01, 0.05)
    overrides["env.scene.terrain.terrain_generator.sub_terrains.random_rough.noise_range"] = (0.005, 0.025)
    overrides["env.scene.terrain.terrain_generator.sub_terrains.random_rough.noise_step"] = 0.005
    if not training:
        overrides["env.curriculum.terrain_levels"] = None
    # Keep the original training perturbations for velocity/joint resets. Only
    # the starting position/yaw and periodic pushes are changed in this stage.
    def encode(value):
        if value is None:
            return "null"
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, tuple):
            return "[" + ",".join(str(item) for item in value) + "]"
        return str(value)

    return [f"{key}={encode(value)}" for key, value in overrides.items()]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    training = args.mode == "train"
    script = args.repo / "scripts" / "reinforcement_learning" / "skrl" / ("train.py" if training else "play.py")
    try:
        if args.checkpoint is not None:
            checkpoint = args.checkpoint.expanduser().resolve()
        elif training:
            checkpoint = numbered_checkpoint(args.repo / "logs" / "skrl" / "unitree_go2_rough" / BASE_RUN)
        else:
            checkpoint = latest_stairs_checkpoint(args.repo)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    task = "Isaac-Velocity-Rough-Unitree-Go2-v0" if training else "Isaac-Velocity-Rough-Unitree-Go2-Play-v0"
    arguments = [
        "--task", task, "--checkpoint", str(checkpoint),
        "--num_envs", str(args.num_envs), "--device", args.device,
        "--viz", args.viz, "--seed", str(args.seed),
    ]
    if training:
        arguments += ["--max_iterations", str(args.max_iterations or 1500)]
    else:
        arguments.append("--real-time")
    arguments += build_overrides(args)
    print(f"[Go2 stairs] Mode: {args.mode}", flush=True)
    print(f"[Go2 stairs] Loading checkpoint: {checkpoint}", flush=True)
    print(f"[Go2 stairs] Log root: {args.repo / 'logs' / 'skrl' / EXPERIMENT}", flush=True)
    if training:
        print("[Go2 stairs] 80% stairs, 2..10 cm risers; 0.3..0.6 m/s; start at terrain level 0.", flush=True)
        print("[Go2 stairs] New stage1 run. This changes the training distribution; assess on stairs separately.", flush=True)
    else:
        height = args.step_height if args.step_height is not None else 0.06
        print(f"[Go2 stairs] Fixed {height * 100:g} cm risers; 0.4 m/s. Episode timeout remains 20 s.", flush=True)
    if args.dry_run:
        print(shlex.join([sys.executable, str(script), *arguments]))
        return
    for required in (args.repo / "isaaclab.sh", script, checkpoint):
        if not required.is_file():
            raise SystemExit(f"Required file not found: {required}")
    os.chdir(args.repo)
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *arguments]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
