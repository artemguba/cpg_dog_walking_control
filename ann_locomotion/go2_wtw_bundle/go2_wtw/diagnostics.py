"""Optional playback CSV; no host transfers during normal training."""
from __future__ import annotations

import atexit
import csv
from pathlib import Path

from .core import FOOT_NAMES, GAIT_NAMES
from .mdp import _as_torch


class ContactRecorder:
    def __init__(self, filename):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate, number = path, 1
        while candidate.exists():
            candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
            number += 1
        self.stream = candidate.open("x", newline="", encoding="utf-8")
        atexit.register(self.stream.close)
        self.writer = csv.writer(self.stream)
        self.writer.writerow([
            "step", "time_s", "episode_step", "gait", "observation_phase", "target_phase",
            "frequency_hz", "duty", "swing_height_m", "command_vx", "actual_vx", "body_height_m", "done",
            *[f"contact_{name}" for name in FOOT_NAMES],
            *[f"target_{name}" for name in FOOT_NAMES],
            *[f"force_{name}" for name in FOOT_NAMES],
            *[f"speed_{name}" for name in FOOT_NAMES],
        ])
        self.last_step = None
        print(f"[GO2_WTW] Contact CSV (env 0): {candidate}", flush=True)

    def record(self, env, command, force, speed, desired):
        step = int(env.common_step_counter)
        if step == self.last_step:
            return
        self.last_step = step
        force = force[0].detach().cpu().tolist()
        speed = speed[0].detach().cpu().tolist()
        desired = desired[0].detach().cpu().tolist()
        phase = float(command.phase[0].item())
        frequency = float(command.frequency[0].item())
        data = env.scene["robot"].data
        body_height = float((_as_torch(data.root_pos_w)[0, 2] - _as_torch(env.scene.env_origins)[0, 2]).item())
        self.writer.writerow([
            step, step * env.step_dt, int(env.episode_length_buf[0].item()),
            GAIT_NAMES[int(command.gait_ids[0].item())], phase, (phase + frequency * env.step_dt) % 1,
            frequency, float(command.duty_factor[0].item()), float(command.swing_height[0].item()),
            float(env.command_manager.get_command("base_velocity")[0, 0].item()),
            float(_as_torch(data.root_lin_vel_b)[0, 0].item()), body_height,
            int(env.reset_buf[0].item()),
            *[int(value > command.cfg.force_threshold) for value in force], *desired, *force, *speed,
        ])
        if step % 100 == 0:
            self.stream.flush()


def record_step(env, command, force, speed, desired):
    recorder = getattr(command, "_contact_recorder", None)
    if recorder is None:
        recorder = command._contact_recorder = ContactRecorder(command.contact_log_path)
    recorder.record(env, command, force, speed, desired)
