"""Walk These Ways reward composition on the current Go2 asset.

Derived from CoRLRewards and LeggedRobot.compute_reward in the MIT-licensed
author repository at 0e7236bdc81ce855cbe3d70345a7899452bdeb1c.
See THIRD_PARTY_NOTICES.txt. This term returns a reward RATE: Isaac Lab's
RewardManager performs the final multiplication by control dt exactly once.
"""
from __future__ import annotations

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .core import aggregate_reward, clearance_penalty, contact_force_reward, contact_velocity_reward
from .mdp import _as_torch, command_parameters15


def raibert_targets(raw_phase, frequency, velocity_command, width, length):
    """Desired XY foot positions in yaw-aligned base frame; FL FR RL RR.

    Port of the author's heuristic. Left feet have positive Y; fore feet
    have positive X. Width/length are full distances, not half distances.
    """
    phase_factor = torch.abs(1.0 - 2.0 * raw_phase) - 0.5
    width = width.unsqueeze(-1)
    length = length.unsqueeze(-1)
    duration = 0.5 / frequency.unsqueeze(-1)
    x_sign = raw_phase.new_tensor([1, 1, -1, -1])
    y_sign = raw_phase.new_tensor([1, -1, 1, -1])
    x = length * x_sign / 2.0 + phase_factor * velocity_command[:, :1] * duration
    y_offset = phase_factor * (velocity_command[:, 2:3] * length / 2.0) * duration
    y_offset = y_offset * x_sign
    y = width * y_sign / 2.0 + y_offset
    return torch.stack((x, y), dim=-1)


class WTWReward(ManagerTermBase):
    """One composed reward, with reset-safe policy-step history buffers."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._robot = env.scene[cfg.params["asset_cfg"].name]
        data = self._robot.data
        self._previous_velocity = _as_torch(data.joint_vel).clone()
        self._previous_target = _as_torch(data.joint_pos_target).clone()
        self._older_target = self._previous_target.clone()
        self._last_contacts = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool)
        self._last_components = {}
        command = env.command_manager.get_term(cfg.params.get("command_name", "gait"))
        self._metric_names = ("tracking_linear", "tracking_yaw", "clearance_error", "placement_error",
                              "positive_rate", "negative_rate", "reward_rate")
        for name in self._metric_names:
            command.metrics[name] = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._previous_velocity[ids] = _as_torch(self._robot.data.joint_vel)[ids]
        self._previous_target[ids] = _as_torch(self._robot.data.joint_pos_target)[ids]
        self._older_target[ids] = self._previous_target[ids]
        self._last_contacts[ids] = False

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        collision_cfg: SceneEntityCfg,
        command_name: str = "gait",
        target_height: float = 0.30,
        foot_radius: float = 0.02,
        sigma_negative: float = 0.02,
    ):
        command = env.command_manager.get_term(command_name)
        targets = command.reward_targets()
        parameters = command_parameters15(env, command_name)
        robot = env.scene[asset_cfg.name]
        data = robot.data
        sensor = env.scene.sensors[sensor_cfg.name]
        foot_forces = _as_torch(sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :]
        foot_velocities = _as_torch(data.body_lin_vel_w)[:, asset_cfg.body_ids, :]
        foot_positions = _as_torch(data.body_pos_w)[:, asset_cfg.body_ids, :]
        force_norm = torch.linalg.vector_norm(foot_forces, dim=-1)
        speed_norm = torch.linalg.vector_norm(foot_velocities, dim=-1)
        origin_height = _as_torch(env.scene.env_origins)[:, 2]
        base_pos = _as_torch(data.root_pos_w)
        base_quat = _as_torch(data.root_quat_w)
        base_velocity = _as_torch(data.root_lin_vel_b)
        base_angular_velocity = _as_torch(data.root_ang_vel_b)
        gravity = _as_torch(data.projected_gravity_b)
        joint_position = _as_torch(data.joint_pos)
        joint_velocity = _as_torch(data.joint_vel)
        torque = _as_torch(data.applied_torque)
        joint_limits = _as_torch(data.soft_joint_pos_limits)
        joint_target = _as_torch(data.joint_pos_target)

        linear = torch.exp(-torch.square(parameters[:, :2] - base_velocity[:, :2]).sum(-1) / 0.25)
        yaw = torch.exp(-torch.square(parameters[:, 2] - base_angular_velocity[:, 2]) / 0.25)
        force_reward = contact_force_reward(force_norm, targets.desired_contact, sigma=100.0)
        velocity_reward = contact_velocity_reward(speed_norm, targets.desired_contact, sigma=10.0)
        clearance = clearance_penalty(targets.raw_phase, targets.desired_contact,
                                      foot_positions[:, :, 2] - origin_height[:, None],
                                      command.swing_height, foot_radius)
        # Only flat, zero pitch/roll commands are exposed in this first port.
        orientation = torch.square(gravity[:, :2]).sum(-1)
        height = torch.square(base_pos[:, 2] - origin_height - target_height - parameters[:, 3])

        # Use the backend's public quaternion operations: beta2 quaternions
        # are xyzw, so historical wxyz helper copies would be incorrect here.
        yaw_rotation = yaw_quat(base_quat).unsqueeze(1).expand(-1, 4, -1)
        relative_position = quat_apply_inverse(yaw_rotation, foot_positions - base_pos[:, None, :])
        desired_position = raibert_targets(targets.raw_phase, command.frequency, parameters[:, :3],
                                           parameters[:, 12], parameters[:, 13])
        placement = torch.square(relative_position[:, :, :2] - desired_position).sum(dim=(1, 2))

        contact = foot_forces[:, :, 2] > 1.0
        contact_filtered = contact | self._last_contacts
        slip = (contact_filtered * foot_velocities[:, :, :2].square().sum(-1)).sum(-1)
        collisions = (_as_torch(env.scene.sensors[collision_cfg.name].data.net_forces_w)
                      [:, collision_cfg.body_ids, :].norm(dim=-1) > 0.1).sum(-1)
        limit_cost = (joint_limits[:, :, 0] - joint_position).clamp_min(0).sum(-1)
        limit_cost += (joint_position - joint_limits[:, :, 1]).clamp_min(0).sum(-1)
        acceleration = torch.square((joint_velocity - self._previous_velocity) / env.step_dt).sum(-1)
        smooth1 = torch.square(joint_target - self._previous_target).sum(-1)
        smooth2 = torch.square(joint_target - 2 * self._previous_target + self._older_target).sum(-1)
        # Following resets, there is no previous policy-step target to compare.
        smooth1 = smooth1 * (env.episode_length_buf > 1)
        smooth2 = smooth2 * (env.episode_length_buf > 2)
        acceleration = acceleration * (env.episode_length_buf > 1)
        action_rate = torch.square(env.action_manager.action.clamp(-10, 10)
                                  - env.action_manager.prev_action.clamp(-10, 10)).sum(-1)

        positive = linear + 0.5 * yaw
        negative = (
            4.0 * force_reward + 4.0 * velocity_reward
            - 30.0 * clearance - 10.0 * placement - 10.0 * height - 5.0 * orientation
            - 0.04 * slip - 5.0 * collisions - 10.0 * limit_cost
            - 0.0001 * torque.square().sum(-1) - 0.0001 * joint_velocity.square().sum(-1)
            - 2.5e-7 * acceleration - 0.01 * action_rate - 0.1 * smooth1 - 0.1 * smooth2
            - 0.02 * base_velocity[:, 2].square() - 0.001 * base_angular_velocity[:, :2].square().sum(-1)
        )
        reward = aggregate_reward(positive, negative, env.step_dt, sigma_negative)
        self._last_components = dict(tracking_linear=linear, tracking_yaw=yaw, clearance_error=clearance,
                                     placement_error=placement, positive_rate=positive,
                                     negative_rate=negative, reward_rate=reward)
        # Episode sums divided by the configured maximum duration, like the
        # standard command metrics. Contact means are logged by WTWCommand.
        for name, value in self._last_components.items():
            command.metrics[name] += value.detach() / env.max_episode_length
        self._older_target.copy_(self._previous_target)
        self._previous_target.copy_(joint_target)
        self._previous_velocity.copy_(joint_velocity)
        self._last_contacts.copy_(contact)
        if command.contact_log_path:
            from .diagnostics import record_step
            record_step(env, command, force_norm, speed_norm, targets.desired_contact)
        return reward


# Lowercase alias is convenient in config files, while keeping a clear class.
wtw_reward = WTWReward
