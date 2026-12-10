"""Multi-clock extension of the published A1 CPG-RL environment.

The paper's environment, reflex filter, observations and rewards are inherited.
The new generator is causal: a target for time t is published before advancing
the neural state from t to t + physics_dt. This module requires Isaac Lab.
"""
from __future__ import annotations
from modules.lab_compat import as_torch

import math
import torch

from modules.multiclock_cpg import MultiClockCPG
from modules.reflex import Reflex
from .cpg_env import CPGUnitreeA1Env
from .cpg_multiclock_env_cfg import configure_multiclock_spaces


def _integer_motor_ratio(motor_period_s: float, physics_dt_s: float) -> int:
    """Reject target schedules that cannot be represented by physics callbacks."""
    if not math.isfinite(motor_period_s) or not math.isfinite(physics_dt_s):
        raise ValueError("Motor and physics periods must be finite seconds")
    if motor_period_s <= 0 or physics_dt_s <= 0:
        raise ValueError("Motor and physics periods must be positive seconds")
    ratio = motor_period_s / physics_dt_s
    rounded = round(ratio)
    if rounded < 1 or not math.isclose(ratio, rounded, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(
            "motor_update_period_s must be an integer multiple of sim.dt; "
            "keep the motor period fixed when refining physics"
        )
    return rounded


class MultiClockCPGUnitreeA1Env(CPGUnitreeA1Env):
    """A1 adapter with independent neural integration, delivery and motor clocks.

    This is a new controller variant. Its matching observation dimensions do not
    establish compatibility with a published pretrained policy.
    """

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        # CLI ablations can alter flags after the config's __post_init__.
        configure_multiclock_spaces(cfg)
        super().__init__(cfg, render_mode, **kwargs)
        # The RL wrapper resets before the first policy action. Own the held
        # motor target now; the published base creates it only during stepping.
        self._processed_actions = as_torch(self._robot.data.default_joint_pos).clone()
        if bool(getattr(self, "_physics_handles_decimation", False)):
            raise RuntimeError(
                "Multi-clock CPG needs one _apply_action callback per physics "
                "step. This backend handles decimation internally. Select an "
                "external-loop backend or implement its supported substep hook."
            )
        self._motor_ratio = _integer_motor_ratio(
            cfg.motor_update_period_s, self.physics_dt
        )
        self.cpg = MultiClockCPG(
            device=self.device,
            num_envs=self.num_envs,
            config=cfg.cpg_config,
            h_s=cfg.neural_h_s,
            g_s=cfg.spike_g_s,
            backend=cfg.cpg_backend,
            topology=cfg.cpg_topology,
            coupling_strength=cfg.cpg_coupling_strength,
            izh_config=cfg.cpg_izh_config,
        )
        self._cpg_action_count = 12
        self._fixed_current_action = None
        if getattr(cfg, "cpg_fixed_current", None) is not None:
            from modules.drive_probe import current_to_policy_action
            self._cpg_action_count = 8
            self._fixed_current_action = current_to_policy_action(cfg.cpg_fixed_current,
                current_gain=self.cpg._izh.cfg.current_gain, omega_range=self.cpg.cfg.omega_range,
                action_scale=cfg.action_scale)
        if cfg.enable_reflex_network:
            reflex_steps = cfg.sim.dt * cfg.decimation / cfg.reflex_h_s
            if not math.isclose(reflex_steps, round(reflex_steps), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("Policy period must be divisible by reflex_h_s")
            # Freeze the postural filter's integration step while refining
            # neural or physical grids. The published default is 1 ms.
            self.reflex = Reflex(
                device=self.device, num_envs=self.num_envs,
                dt=cfg.reflex_h_s, decimation=round(reflex_steps),
                config=cfg.reflex_config,
            )

        # Kinematics produces hip FL FR RL RR, then thigh, then calf. Map by
        # name rather than assuming the articulation happens to use that order.
        expected = [
            f"{leg}_{joint}_joint"
            for joint in ("hip", "thigh", "calf")
            for leg in ("FL", "FR", "RL", "RR")
        ]
        actual = list(self._robot.joint_names)
        if len(actual) != 12 or set(actual) != set(expected):
            raise ValueError(
                "The A1 adapter requires the 12 named Unitree leg joints. "
                "A different asset needs an explicit kinematic and joint map."
            )
        self._cpg_joint_indices = [actual.index(name) for name in expected]
        self._feet_ids = []
        self._ordered_feet_link_ids = []
        for leg in ("FL", "FR", "RL", "RR"):
            sensor_ids, _ = self._contact_sensor.find_bodies(f"^{leg}_foot$")
            robot_ids, _ = self._robot.find_bodies(f"^{leg}_foot$")
            if len(sensor_ids) != 1 or len(robot_ids) != 1:
                raise ValueError(f"Expected exactly one named {leg}_foot body")
            self._feet_ids.append(sensor_ids[0])
            self._ordered_feet_link_ids.append(robot_ids[0])
        if hasattr(self, "feet_link_ids"):
            self.feet_link_ids = self._ordered_feet_link_ids
        self._reflex_correction = torch.zeros(
            self.num_envs, 4, 3, device=self.device
        )
        self._target_due = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._motor_ticks_until_update = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._command_valid = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._physics_apply_count = 0
        self._applies_since_policy = None
        self._previous_policy_apply_count = 0
        self.cpg.reset(torch.arange(self.num_envs, device=self.device))

    def _pre_physics_step(self, actions: torch.Tensor):
        # Validate the complete policy output, including postural corrections,
        # before latching inputs or mutating either controller's state.
        if not isinstance(actions, torch.Tensor):
            raise TypeError("Policy actions must be a torch.Tensor")
        expected_shape = (self.num_envs, int(self.cfg.action_space))
        if tuple(actions.shape) != expected_shape:
            raise ValueError(f"Expected policy actions shaped {expected_shape}, got {tuple(actions.shape)}")
        if not bool(torch.isfinite(actions).all()):
            raise ValueError("Policy actions must all be finite, including postural corrections")
        # Count actual callbacks instead of relying only on a backend flag.
        if self._applies_since_policy is not None:
            self._previous_policy_apply_count = self._applies_since_policy
            if self._applies_since_policy != self.cfg.decimation:
                raise RuntimeError(
                    "Actual _apply_action calls did not match decimation: "
                    f"{self._applies_since_policy} != {self.cfg.decimation}"
                )
        self._applies_since_policy = 0
        self._actions = actions.clone()
        if self._fixed_current_action is None:
            cpg_actions = self._actions[:, :12]
        else:
            drive = torch.full_like(self._actions[:, :4], self._fixed_current_action)
            cpg_actions = torch.cat((self._actions[:, :8], drive), dim=1)
        self.cpg.latch_actions(cpg_actions * self.cfg.action_scale)

        # Preserve the published reflex filter's policy-rate update. Its step
        # is separate from neural_h_s and spike_g_s.
        if self.cfg.enable_reflex_network:
            self._reflex_correction = self.reflex.get_adjustments(
                self._actions[:, self._cpg_action_count:] * self.cfg.action_scale
            )
        else:
            self._reflex_correction.zero_()

    def _apply_action(self):
        # The available CPG state belongs to the beginning of this interval.
        feet = self.cpg.foot_positions()
        if self.cfg.enable_reflex_network and not self.cfg.reflex_config.joint_pos_correction_mode:
            feet = feet + self._reflex_correction
        joints = self.cpg.compute_inverse_kinematics(feet)
        if self.cfg.enable_reflex_network and self.cfg.reflex_config.joint_pos_correction_mode:
            joints = joints + self._reflex_correction
        targets = joints.permute(0, 2, 1).reshape(self.num_envs, 12)
        target_valid = (
            self.cpg.valid
            & torch.isfinite(feet).all(dim=(1, 2))
            & torch.isfinite(joints).all(dim=(1, 2))
        )
        if self.cfg.hold_standing_until_cpg_valid:
            # A static asset pose is an explicit startup/failure policy, not a
            # synthetic oscillation. Validity remains visible to evaluation.
            standing_joints = as_torch(self._robot.data.default_joint_pos)[:, self._cpg_joint_indices]
            standing_joints = standing_joints.reshape(self.num_envs, 3, 4).permute(0, 2, 1)
            joints = torch.where(target_valid[:, None, None], joints, standing_joints)
            standing_feet = self.cpg.compute_forward_kinematics(standing_joints)
            feet = torch.where(target_valid[:, None, None], feet, standing_feet)
            targets = joints.permute(0, 2, 1).reshape(self.num_envs, 12)

        # Motor target update frequency is independent of neural and policy
        # frequencies. A reset environment obtains a fresh target immediately.
        due = self._target_due | (self._motor_ticks_until_update == 0)
        in_articulation_order = torch.empty_like(self._processed_actions)
        in_articulation_order[:, self._cpg_joint_indices] = targets
        publish_targets = torch.where(due.unsqueeze(1), in_articulation_order, self._processed_actions)
        if not bool(torch.isfinite(publish_targets).all()):
            raise FloatingPointError("Nonfinite joint targets rejected before publishing to physics")
        self._processed_actions.copy_(publish_targets)
        self._foot_position_targets.copy_(
            torch.where(due[:, None, None], feet, self._foot_position_targets)
        )
        self._joint_position_targets.copy_(
            torch.where(due[:, None, None], joints, self._joint_position_targets)
        )
        self._robot.set_joint_position_target(self._processed_actions)
        self._command_valid.copy_(torch.where(due, target_valid, self._command_valid))
        self._motor_ticks_until_update.copy_(
            torch.where(due, self._motor_ratio - 1, self._motor_ticks_until_update - 1)
        )
        self._target_due.zero_()

        # Integrate with currently latched inputs for the NEXT physical tick.
        # A future feedback implementation must latch only measurements already
        # available here, never the result of the upcoming physics step.
        self.cpg.advance(self.physics_dt)
        self._physics_apply_count += 1
        if self._applies_since_policy is not None:
            self._applies_since_policy += 1

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = as_torch(self._robot._ALL_INDICES)
        super()._reset_idx(env_ids)
        if hasattr(self, "_target_due"):
            self._target_due[env_ids] = True
            self._motor_ticks_until_update[env_ids] = 0
            self._command_valid[env_ids] = False
            self._reflex_correction[env_ids] = 0.0
            self._processed_actions[env_ids] = as_torch(self._robot.data.default_joint_pos)[env_ids]

    def _get_observations(self):
        obs = super()._get_observations()
        if not hasattr(self, "_physics_apply_count"):
            return obs
        # Startup neural readout may be invalid until enough actual bursts
        # arrive. Report that state rather than injecting a sinusoidal fallback.
        log = self.extras.setdefault("log", {})
        # Readout availability and finite published commands are diagnostics;
        # neither quantity establishes a preserved gait or successful episode.
        log["CPG/readout_valid_fraction"] = self.cpg.valid.float().mean()
        log["CPG/command_valid_fraction"] = self._command_valid.float().mean()
        izh = getattr(self.cpg, "_izh", None)
        if izh is not None:
            log["CPG/numerical_failure_fraction"] = izh.numerical_failure.float().mean()
        log["CPG/physics_apply_count"] = self._physics_apply_count
        log["CPG/previous_policy_apply_count"] = self._previous_policy_apply_count
        return obs
