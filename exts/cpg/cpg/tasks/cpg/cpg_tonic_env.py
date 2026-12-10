"""Nominal forward training with tonic Izh excitation and centred tracking rewards."""
import torch

from modules.lab_compat import as_torch
from modules.tonic_locomotion import tonic_reward_terms
from .cpg_multiclock_env import MultiClockCPGUnitreeA1Env


class TonicCPGUnitreeGo2Env(MultiClockCPGUnitreeA1Env):
    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.cpg_backend != "izh" or cfg.cpg_fixed_current is None:
            raise ValueError("The tonic task requires a fixed-current Izh controller")
        super().__init__(cfg, render_mode, **kwargs)
        for key in ("standing_tracking_baseline", "phase_contact_match", "fall_penalty"):
            self._episode_sums[key] = torch.zeros(self.num_envs, device=self.device)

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
