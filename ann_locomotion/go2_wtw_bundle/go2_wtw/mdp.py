"""Isaac Lab v3.0.0-beta2 integration of Walk These Ways gait targets.

The baseline Go2 PD controller, simulator and skrl PPO are retained. This
module ports gait conditioning and rewards; it does not claim to port the
authors' complete concurrent state-estimation/adaptation architecture.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as functional

from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from .core import (
    COMMAND_DIM,
    FOOT_NAMES,
    GAIT_NAMES,
    GAIT_PARAMETERS,
    GaitTargets,
    clearance_penalty,
    contact_force_reward,
    contact_velocity_reward,
    gait_targets,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _as_torch(value):
    """beta2 backend arrays expose a .torch view; native tensors also work."""
    return value if isinstance(value, torch.Tensor) else value.torch


def _force_magnitudes(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # Match the source's latest-step forces, rather than a history maximum.
    sensor = env.scene.sensors[sensor_cfg.name]
    force = _as_torch(sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :]
    return torch.linalg.vector_norm(force, dim=-1)


def _speed_magnitudes(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    velocity = _as_torch(robot.data.body_lin_vel_w)[:, asset_cfg.body_ids, :]
    return torch.linalg.vector_norm(velocity, dim=-1)


def _validate_range(name: str, values: tuple[float, float], minimum: float, maximum: float | None = None):
    if len(values) != 2 or not all(math.isfinite(value) for value in values) or not minimum <= values[0] <= values[1]:
        raise ValueError(f"Invalid {name}: {values}.")
    if maximum is not None and values[1] > maximum:
        raise ValueError(f"{name} must not exceed {maximum}.")


class WTWCommand(CommandTerm):
    """Per-environment WTW oscillator and 10-D gait command.

    Observation order: frequency, theta, phi, psi, duty, swing height,
    sin(2*pi*warped_foot_phase)[FL, FR, RL, RR]. The shape never depends on
    the selected training subset or playback mode.
    """

    def __init__(self, cfg: WTWCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if cfg.mode not in ("random", "cycle", "fixed"):
            raise ValueError("WTW mode must be random, cycle or fixed.")
        if not cfg.gait_names or len(set(cfg.gait_names)) != len(cfg.gait_names):
            raise ValueError("gait_names must be nonempty, with no duplicates.")
        if set(cfg.gait_names).difference(GAIT_NAMES):
            raise ValueError(f"Unknown gait; available names: {GAIT_NAMES}.")
        if cfg.mode == "fixed" and len(cfg.gait_names) != 1:
            raise ValueError("Fixed mode requires one gait name.")
        _validate_range("frequency_range", cfg.frequency_range, 0.01)
        _validate_range("duty_range", cfg.duty_range, 0.01, 0.99)
        _validate_range("swing_height_range", cfg.swing_height_range, 0.0)
        _validate_range("resampling_time_range", cfg.resampling_time_range, 0.01)
        if cfg.kappa <= 0.0 or cfg.force_threshold <= 0.0 or not 0.0 < cfg.transition_width < 0.25:
            raise ValueError("kappa/force_threshold must be positive; transition_width must lie in (0,.25).")

        self.gait_names = GAIT_NAMES
        self._all_ids = torch.arange(self.num_envs, device=self.device)
        self._available_ids = torch.tensor([GAIT_NAMES.index(g) for g in cfg.gait_names], device=self.device)
        self._parameter_table = torch.tensor([GAIT_PARAMETERS[g] for g in GAIT_NAMES], device=self.device)
        self.gait_ids = self._available_ids[0].expand(self.num_envs).clone()
        self._cycle_cursor = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.frequency = torch.full_like(self.phase, sum(cfg.frequency_range) / 2.0)
        self.duty_factor = torch.full_like(self.phase, sum(cfg.duty_range) / 2.0)
        self.swing_height = torch.full_like(self.phase, sum(cfg.swing_height_range) / 2.0)
        self._advance_frequency = self.frequency.clone()
        self._command_dt = env.step_dt
        self._command = torch.zeros((self.num_envs, COMMAND_DIM), device=self.device)
        self._verbose = cfg.verbose or os.environ.get("GO2_WTW_VERBOSE", "0") == "1"
        self._last_verbose_gait = None
        self.contact_log_path = os.environ.get("GO2_WTW_CONTACT_LOG")

        self._feet_sensor = SceneEntityCfg("contact_forces", body_names=list(FOOT_NAMES), preserve_order=True)
        self._feet_asset = SceneEntityCfg("robot", body_names=list(FOOT_NAMES), preserve_order=True)
        self._feet_sensor.resolve(env.scene)
        self._feet_asset.resolve(env.scene)
        if len(self._feet_sensor.body_ids) != 4 or len(self._feet_asset.body_ids) != 4:
            raise ValueError(f"Expected exactly four feet in {FOOT_NAMES} order.")
        print(f"[GO2_WTW] Ordered feet: {FOOT_NAMES}; contact IDs={self._feet_sensor.body_ids}")

        self._agreement_sum = torch.zeros((self.num_envs, 4), device=self.device)
        self._agreement_count = torch.zeros_like(self._agreement_sum)
        self._force_score_sum = torch.zeros_like(self._agreement_sum)
        self._velocity_score_sum = torch.zeros_like(self._agreement_sum)
        self._score_count = torch.zeros_like(self._agreement_sum)
        for key in ("contact_adherence", "force_score", "velocity_score"):
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)
        self._refresh_command()

    @property
    def command(self) -> torch.Tensor:
        return self._command

    @property
    def parameters(self) -> torch.Tensor:
        return self._parameter_table[self.gait_ids]

    @property
    def foot_phases(self) -> torch.Tensor:
        return gait_targets(self.phase, self.parameters, self.duty_factor, self.cfg.kappa).raw_phase

    def reward_targets(self) -> GaitTargets:
        """Targets aligned with the physics step whose reward is evaluated.

        Lab evaluates rewards before CommandManager.compute; observations
        contain the previous oscillator state. Advance exactly one control
        interval to score the contacts resulting from that observed clock.
        """
        return gait_targets(
            self.phase + self.frequency * self._env.step_dt, self.parameters, self.duty_factor, self.cfg.kappa
        )

    def target_foot_phases(self) -> torch.Tensor:
        return self.reward_targets().raw_phase

    def _resolve_ids(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return self._all_ids
        if isinstance(env_ids, slice):
            return self._all_ids[env_ids]
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = self._resolve_ids(env_ids)
        if ids.numel() == 0:
            return {}
        agreement = self._agreement_sum[ids].sum(dim=0) / self._agreement_count[ids].sum(dim=0).clamp_min(1.0)
        force = self._force_score_sum[ids].sum(dim=0) / self._score_count[ids].sum(dim=0).clamp_min(1.0)
        velocity = self._velocity_score_sum[ids].sum(dim=0) / self._score_count[ids].sum(dim=0).clamp_min(1.0)
        # Synchronize only at episode resets, like the base command metrics.
        scores = torch.stack((agreement, force, velocity), dim=-1).detach().cpu().tolist()
        counts = self._score_count[ids].sum(dim=0).detach().cpu().tolist()
        self.phase[ids] = 0.0  # authors also reset their gait index to zero
        self._cycle_cursor[ids] = -1
        extras = super().reset(ids)
        for index, name in enumerate(GAIT_NAMES):
            if counts[index] > 0:
                extras[f"contact_adherence_{name}"] = scores[index][0]
                extras[f"force_score_{name}"] = scores[index][1]
                extras[f"velocity_score_{name}"] = scores[index][2]
        for buffer in (
            self._agreement_sum, self._agreement_count, self._force_score_sum,
            self._velocity_score_sum, self._score_count,
        ):
            buffer[ids] = 0.0
        return extras

    def compute(self, dt: float):
        self._command_dt = dt
        # Resampling occurs before _update_command in the base class. Latch
        # the frequency of the just-completed action so a frequency switch
        # does not retrospectively alter that interval's oscillator advance.
        self._advance_frequency.copy_(self.frequency)
        super().compute(dt)

    def _resample_command(self, env_ids: Sequence[int]):
        ids = self._resolve_ids(env_ids)
        if self.cfg.mode == "random":
            choices = torch.randint(len(self._available_ids), (ids.numel(),), device=self.device)
        elif self.cfg.mode == "cycle":
            self._cycle_cursor[ids] = (self._cycle_cursor[ids] + 1) % len(self._available_ids)
            choices = self._cycle_cursor[ids]
        else:
            choices = torch.zeros(ids.numel(), device=self.device, dtype=torch.long)
        self.gait_ids[ids] = self._available_ids[choices]
        for buffer, limits in (
            (self.frequency, self.cfg.frequency_range),
            (self.duty_factor, self.cfg.duty_range),
            (self.swing_height, self.cfg.swing_height_range),
        ):
            buffer[ids] = torch.empty(ids.numel(), device=self.device).uniform_(*limits)
        self._refresh_command()
        self._print_gait_change(ids)

    def set_gait(self, name: str, env_ids: Sequence[int] | None = None):
        """Set the named gait immediately, preserving phase and other commands.

        Automatic resampling remains active and may change the selection
        again. This API does not imply an untrained gait
        will work when it was excluded from the training subset.
        """
        if name not in GAIT_PARAMETERS:
            raise ValueError(f"Unknown gait {name!r}; choose from {GAIT_NAMES}.")
        ids = self._resolve_ids(env_ids)
        self.gait_ids[ids] = GAIT_NAMES.index(name)
        self._refresh_command()
        self._print_gait_change(ids)

    def _print_gait_change(self, ids):
        # CLI playback diagnostics only: no CPU transfers in normal training.
        if self._verbose and bool(torch.any(ids == 0).item()):
            gait_id = int(self.gait_ids[0].item())
            if gait_id != self._last_verbose_gait:
                print(
                    f"[GO2_WTW] env0 gait={GAIT_NAMES[gait_id]}, "
                    f"frequency={float(self.frequency[0]):.2f} Hz, "
                    f"duty={float(self.duty_factor[0]):.2f}, height={float(self.swing_height[0]):.3f} m",
                    flush=True,
                )
                self._last_verbose_gait = gait_id

    def _update_command(self):
        self.phase[:] = torch.remainder(self.phase + self._advance_frequency * self._command_dt, 1.0)
        self._refresh_command()

    def _refresh_command(self):
        targets = gait_targets(self.phase, self.parameters, self.duty_factor, self.cfg.kappa)
        self._command[:, 0] = self.frequency
        self._command[:, 1:4] = self.parameters
        self._command[:, 4] = self.duty_factor
        self._command[:, 5] = self.swing_height
        self._command[:, 6:10] = targets.clock

    def _update_metrics(self):
        targets = self.reward_targets()
        force = _force_magnitudes(self._env, self._feet_sensor)
        speed = _speed_magnitudes(self._env, self._feet_asset)
        contacts = force > self.cfg.force_threshold
        duty = self.duty_factor.unsqueeze(-1)
        desired = targets.raw_phase < duty
        # Exclude ambiguous transitions and initial settling after each reset.
        circular_distance = torch.abs(torch.remainder(targets.raw_phase - duty / 2.0 + 0.5, 1.0) - 0.5)
        valid = torch.abs(duty / 2.0 - circular_distance) > self.cfg.transition_width
        settled = self._env.episode_length_buf >= 10
        valid &= settled.unsqueeze(-1)
        membership = functional.one_hot(self.gait_ids, num_classes=4).to(force.dtype)
        agreement = ((contacts == desired) & valid).sum(dim=-1).to(force.dtype)
        self._agreement_sum += membership * agreement.unsqueeze(-1)
        self._agreement_count += membership * valid.sum(dim=-1).unsqueeze(-1)
        valid_membership = membership * settled.unsqueeze(-1)
        self._force_score_sum += valid_membership * (
            1.0 + contact_force_reward(force, targets.desired_contact)
        ).unsqueeze(-1)
        self._velocity_score_sum += valid_membership * (
            1.0 + contact_velocity_reward(speed, targets.desired_contact)
        ).unsqueeze(-1)
        self._score_count += valid_membership
        self.metrics["contact_adherence"][:] = self._agreement_sum.sum(dim=-1) / self._agreement_count.sum(
            dim=-1
        ).clamp_min(1.0)
        self.metrics["force_score"][:] = self._force_score_sum.sum(dim=-1) / self._score_count.sum(dim=-1).clamp_min(1.0)
        self.metrics["velocity_score"][:] = self._velocity_score_sum.sum(dim=-1) / self._score_count.sum(
            dim=-1
        ).clamp_min(1.0)


@configclass
class WTWCommandCfg(CommandTermCfg):
    class_type: type = WTWCommand
    gait_names: tuple[str, ...] = GAIT_NAMES
    mode: str = "random"
    resampling_time_range: tuple[float, float] = (8.0, 12.0)
    frequency_range: tuple[float, float] = (2.0, 3.0)
    duty_range: tuple[float, float] = (0.5, 0.5)
    swing_height_range: tuple[float, float] = (0.05, 0.12)
    kappa: float = 0.07
    force_threshold: float = 5.0
    transition_width: float = 0.04
    body_height_offset: float = 0.0
    body_pitch: float = 0.0
    body_roll: float = 0.0
    stance_width: float = 0.30
    stance_length: float = 0.40
    auxiliary_reward: float = 0.0
    verbose: bool = False


def gait_observation(env: ManagerBasedRLEnv, command_name: str = "gait") -> torch.Tensor:
    return env.command_manager.get_command(command_name)


def command_parameters15(
    env: ManagerBasedRLEnv,
    command_name: str = "gait",
    velocity_command_name: str = "base_velocity",
) -> torch.Tensor:
    """Raw 15-D WTW command vector; observation scales are set by env_cfg.

    Order: vx,vy,yaw,height_offset,frequency,theta,phi,psi,duty,swing_height,
    pitch,roll,stance_width,stance_length,auxiliary_reward. The initial port
    fixes height/pitch/roll/stance commands; the gait-specific parameters
    and oscillator remain per-environment commands.
    """
    command: WTWCommand = env.command_manager.get_term(command_name)
    velocity = env.command_manager.get_command(velocity_command_name)
    result = torch.zeros((env.num_envs, 15), device=velocity.device, dtype=velocity.dtype)
    result[:, :3] = velocity[:, :3]
    result[:, 3] = command.cfg.body_height_offset
    result[:, 4] = command.frequency
    result[:, 5:8] = command.parameters
    result[:, 8] = command.duty_factor
    result[:, 9] = command.swing_height
    result[:, 10] = command.cfg.body_pitch
    result[:, 11] = command.cfg.body_roll
    result[:, 12] = command.cfg.stance_width
    result[:, 13] = command.cfg.stance_length
    result[:, 14] = command.cfg.auxiliary_reward
    return result


def clock_inputs(env: ManagerBasedRLEnv, command_name: str = "gait") -> torch.Tensor:
    """Four duration-warped sine clocks in FL, FR, RL, RR order."""
    return env.command_manager.get_command(command_name)[:, 6:10]


def previous_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The action preceding env.action_manager.action, supplied by Lab."""
    return _as_torch(env.action_manager.prev_action).clamp(-10.0, 10.0)


def policy_frame(env: ManagerBasedRLEnv, command_name: str = "gait") -> torch.Tensor:
    """Author-ordered, scaled 70-D observation with original noise and clips.

    One observation term ensures that Lab's history flattens as complete
    successive frames, matching WTW's frame-major HistoryWrapper layout.
    Base velocities are deliberately absent, as in the author's recipe.
    """
    robot = env.scene["robot"]
    gravity = _as_torch(robot.data.projected_gravity_b)
    joint_position = _as_torch(robot.data.joint_pos) - _as_torch(robot.data.default_joint_pos)
    joint_velocity = _as_torch(robot.data.joint_vel) * 0.05
    if env.cfg.observations.policy.enable_corruption:
        gravity = gravity + (2 * torch.rand_like(gravity) - 1) * 0.05
        joint_position = joint_position + (2 * torch.rand_like(joint_position) - 1) * 0.01
        joint_velocity = joint_velocity + (2 * torch.rand_like(joint_velocity) - 1) * 0.075
    scales = gravity.new_tensor((2, 2, 0.25, 2, 1, 1, 1, 1, 1, 0.15, 0.3, 0.3, 1, 1, 1))
    commands = command_parameters15(env, command_name) * scales
    action = _as_torch(env.action_manager.action).clamp(-10.0, 10.0)
    return torch.cat((gravity, commands, joint_position, joint_velocity, action,
                      previous_action(env), clock_inputs(env, command_name)), dim=-1).clamp(-100.0, 100.0)


def tracking_contacts_shaped_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "gait",
    sigma: float = 100.0,
) -> torch.Tensor:
    """Negative WTW swing-force penalty: configure a positive weight."""
    command: WTWCommand = env.command_manager.get_term(command_name)
    return contact_force_reward(_force_magnitudes(env, sensor_cfg), command.reward_targets().desired_contact, sigma)


def tracking_contacts_shaped_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "gait",
    sigma: float = 10.0,
) -> torch.Tensor:
    """Negative WTW stance-speed penalty, using full XYZ foot velocity."""
    command: WTWCommand = env.command_manager.get_term(command_name)
    return contact_velocity_reward(_speed_magnitudes(env, asset_cfg), command.reward_targets().desired_contact, sigma)


def feet_clearance_cmd_linear(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "gait",
    foot_radius: float = 0.02,
) -> torch.Tensor:
    """Positive WTW clearance cost for the flat-plane task."""
    command: WTWCommand = env.command_manager.get_term(command_name)
    targets = command.reward_targets()
    robot = env.scene[asset_cfg.name]
    height = _as_torch(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2]
    height = height - _as_torch(env.scene.env_origins)[:, 2].unsqueeze(-1)
    return clearance_penalty(targets.raw_phase, targets.desired_contact, height, command.swing_height, foot_radius)
