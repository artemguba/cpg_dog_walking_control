"""Nominal forward training with tonic Izh excitation and centred tracking rewards."""
import torch

from modules.lab_compat import as_torch
from modules.tonic_locomotion import tonic_observation_motion, tonic_reward_terms, verify_go2_kinematics
from .cpg_multiclock_env import MultiClockCPGUnitreeA1Env


class TonicCPGUnitreeGo2Env(MultiClockCPGUnitreeA1Env):
    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.cpg_backend != "izh" or cfg.cpg_fixed_current is None:
            raise ValueError("The tonic task requires a fixed-current Izh controller")
        super().__init__(cfg, render_mode, **kwargs)
        if getattr(cfg, "tonic_live_cpg", False):
            from intels00.fast.live import enable_live, verify_live
            if (self.physics_dt != .005 or cfg.decimation != 4 or cfg.cpg_fixed_current != 5.
                    or cfg.action_scale != .5 or cfg.cpg_config.hip_y_left_sign != 1):
                raise ValueError("Live CPG requires the corrected tonic Go2 training configuration")
            print("[INTELS] Checking live CUDA against PyTorch before PPO", flush=True)
            verify_live(self.cpg)
            enable_live(self.cpg)
            print("[INTELS] Stateful CUDA enabled for tonic Go2 PPO", flush=True)
        for key in ("standing_tracking_baseline", "phase_contact_match", "fall_penalty"):
            self._episode_sums[key] = torch.zeros(self.num_envs, device=self.device)

    def _apply_action(self):
        # Wait for one physics update so link poses and joints are synchronous.
        # This counter spans resets. No additional step or policy action is taken.
        if self._physics_apply_count == 1:
            verify_go2_kinematics(self.cpg, self._robot.data, self._cpg_joint_indices,
                                  self._ordered_feet_link_ids)
        super()._apply_action()

    def _observation_motion(self):
        linear, angular, gravity, joints = tonic_observation_motion(self._robot)
        if len(angular) != self.num_envs:
            raise RuntimeError("PhysX returned an incomplete Go2 batch")
        # Linear velocity is telemetry only. Keep the 88-channel observation
        # layout, including subtraction of the joint rest velocity upstream.
        self._obs_vx = linear[:, 0].mean()
        self._obs_vx_mae = (linear[:, 0] - self._commands[:, 0]).abs().mean()
        return angular, gravity, joints

    def _get_observations(self):
        # RSL-RL may hold the log dict from previous steps until the update.
        if hasattr(self, "_physics_apply_count"):
            self.extras["log"] = dict(self.extras.get("log", {}))
        obs = super()._get_observations()
        if not hasattr(self, "_physics_apply_count"):
            return obs
        if not getattr(self, "_velocity_source_logged", False):
            print("[CPG] Tonic policy/critic velocities from live PhysX", flush=True)
            self._velocity_source_logged = True
        self.extras["log"]["Go2/obs_vx_m_s"] = self._obs_vx
        self.extras["log"]["Go2/obs_vx_mae_m_s"] = self._obs_vx_mae
        return obs

    def _get_rewards(self):
        reward = super()._get_rewards()
        force = as_torch(self._contact_sensor.data.net_forces_w)[:, self._feet_ids]
        contacts = torch.linalg.vector_norm(force, dim=-1) > 1.
        terms = tonic_reward_terms(self._commands, contacts, self.cpg._theta, self.cpg.phase_valid,
            self.reset_terminated, dt=self.step_dt, linear_scale=self.cfg.lin_vel_reward_scale,
            yaw_scale=self.cfg.yaw_rate_reward_scale, contact_scale=self.cfg.tonic_contact_reward_scale,
            fall_penalty=self.cfg.tonic_fall_penalty)
        for name, value in terms.items():
            self._episode_sums[name] += value
            reward = reward + value
        return reward
