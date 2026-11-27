"""Independent neural clocks for the published CPG foot and IK interface.

This is an extension of visual_postural_cpgrl, not its published controller.
``backend='phase'`` retains the amplitude dynamics and adds sampled, row-
normalized coupling. ``backend='izh'`` reads phase from measured neural bursts.
The 28 CPG observations retain their original layout, not policy compatibility.
All public time arguments are seconds; Izhikevich's native equations use ms.
"""
from __future__ import annotations

import math
from dataclasses import replace
from numbers import Integral
from typing import Any

import torch

from .cpg import CPG, CPGCfg
from .neural_clock import NeuralClock


def topology_matrix(name: str, *, device: str | torch.device = "cpu", dtype=torch.float32):
    """Return a zero-diagonal adjacency with unit absolute incoming row sum.

    Module order is FL, FR, RL, RR. A 2-by-2 undirected ladder is C4, so it
    deliberately has no separate topology label here.
    """
    key = str(name).lower()
    aliases = {"p4": "chain", "c4": "ring", "k1,3": "star", "k4": "full", "uncoupled": "none"}
    key = aliases.get(key, key)
    graphs = {
        "none": [],
        "chain": [(0, 1), (1, 3), (3, 2)],
        "ring": [(0, 1), (1, 3), (3, 2), (2, 0)],
        "star": [(0, 1), (0, 2), (0, 3)],
        "full": [(i, j) for i in range(4) for j in range(i + 1, 4)],
    }
    if key not in graphs:
        raise ValueError(f"Unknown topology {name!r}; choose none, chain, ring, star, full")
    weights = torch.zeros(4, 4, device=device, dtype=dtype)
    for i, j in graphs[key]:
        weights[i, j] = weights[j, i] = 1.0
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)


class MultiClockCPG(CPG):
    """Batched rhythm generator with independent integration and exchange clocks.

    ``latch_actions`` sets the 12 published modulation actions. ``advance``
    evolves the rhythm for the requested physical duration. ``foot_positions``
    only reads the current state. Isaac adapters should use these separately.

    ``map_foot_positions`` retains the legacy convenience of evolving by
    ``dt * decimation``; never call it after an explicit ``advance`` for the
    same interval. A phase coupling gain is in s^-1; an Izh coupling gain is
    conductance in the neural model's native units. Their numbers are not an
    equal-gain comparison across the two neuronal models.
    """

    def __init__(
        self,
        device: str | torch.device = "cpu",
        num_envs: int = 1,
        config: CPGCfg | None = None,
        h_s: float = 0.0001,
        g_s: float = 0.001,
        backend: str = "phase",
        topology: str = "ring",
        coupling_strength: float | None = None,
        izh_config: Any = None,
        dt: float = 0.001,
        decimation: int = 1,
    ):
        if not isinstance(num_envs, Integral) or isinstance(num_envs, bool) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        for label, value in [("h_s", h_s), ("g_s", g_s), ("dt", dt)]:
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive seconds")
        if not isinstance(decimation, Integral) or isinstance(decimation, bool) or decimation < 1:
            raise ValueError("decimation must be a positive integer")
        if backend not in ("phase", "izh"):
            raise ValueError("backend must be 'phase' or 'izh'")
        if coupling_strength is not None and (not math.isfinite(coupling_strength) or coupling_strength < 0):
            raise ValueError("coupling_strength must be finite and nonnegative")
        super().__init__(device=device, num_envs=int(num_envs), dt=dt, decimation=int(decimation), config=config or CPGCfg())
        self.h_s, self.g_s = float(h_s), float(g_s)
        self.backend = backend
        self.topology = topology
        self.weights = topology_matrix(topology, device=self.device, dtype=self._r.dtype)
        self.clock = NeuralClock(self.h_s, self.g_s, num_envs=self.num_envs, device=self.device)
        self._held_theta = self._theta.clone()
        self._held_radius = self._r.sum(dim=-1) * 0.5
        self.phase_valid = torch.ones(self.num_envs, 4, dtype=torch.bool, device=self.device)
        self._pending_spikes = torch.zeros(self.num_envs, 8, dtype=torch.int64, device=self.device)
        self._izh = None
        if backend == "izh":
            from .izh_neurons import IzhConfig, IzhNeuralCore
            if izh_config is None:
                izh_config = IzhConfig()
            elif isinstance(izh_config, dict):
                izh_config = IzhConfig(**izh_config)
            elif not isinstance(izh_config, IzhConfig):
                raise TypeError("izh_config must be IzhConfig, a configuration dict, or None")
            aliases = {"p4": "chain", "c4": "ring", "k1,3": "star", "k4": "full", "uncoupled": "none"}
            updates = {"topology": aliases.get(str(topology).lower(), str(topology).lower())}
            if coupling_strength is not None:
                updates["coupling_strength"] = float(coupling_strength)
            izh_config = replace(izh_config, **updates)
            self._izh = IzhNeuralCore(config=izh_config, num_envs=self.num_envs, device=self.device, dtype=self._r.dtype)
            self.coupling_strength = float(izh_config.coupling_strength)
            self.phase_valid.zero_()
        else:
            self.coupling_strength = float(self.cfg.coupling_strength if coupling_strength is None else coupling_strength)
            if not math.isfinite(self.coupling_strength) or self.coupling_strength < 0:
                raise ValueError("phase coupling_strength must be finite and nonnegative")

    @property
    def valid(self):
        """Per-environment validity; no synthetic rhythm replaces invalid bursts."""
        return self.phase_valid.all(dim=1)

    @torch.no_grad()
    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return
        super().reset(ids)
        self.clock.reset(ids)
        self._pending_spikes[ids] = 0
        if self._izh is not None:
            self._izh.reset(ids)
            theta, theta_dot, valid = self._izh.phase_readout()
            self._theta[ids], self._theta_dot[ids] = theta[ids], theta_dot[ids]
            self.phase_valid[ids] = valid[ids]
        else:
            self.phase_valid[ids] = True
        self._held_theta[ids] = self._theta[ids]
        self._held_radius[ids] = self._r[ids].sum(dim=-1) * 0.5

    @torch.no_grad()
    def latch_actions(self, actions):
        if not isinstance(actions, torch.Tensor):
            raise TypeError("Actions must be a torch.Tensor")
        if actions.shape != (self.num_envs, 12):
            raise ValueError(f"Expected actions shaped ({self.num_envs}, 12), got {tuple(actions.shape)}")
        if actions.device != self._r.device:
            raise ValueError("Actions and CPG must be on the same device")
        if not torch.isfinite(actions).all():
            raise ValueError("Actions must be finite before the physics step")
        clipped = actions.detach().to(dtype=self._r.dtype).clamp(-1, 1)
        self._mu[:, :, 0] = self.scale_actions(clipped[:, :4], *self.cfg.mu_range)
        self._mu[:, :, 1] = self.scale_actions(clipped[:, 4:8], *self.cfg.mu_range)
        self._omega.copy_(self.scale_actions(clipped[:, 8:12], *self.cfg.omega_range))
        if self._izh is not None:
            self._izh.set_omega(self._omega)

    @torch.no_grad()
    def advance(self, duration_s: float):
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("duration_s must be finite and nonnegative seconds")
        self.clock.advance(duration_s, integrate=self._integrate, deliver=self._exchange)

    @torch.no_grad()
    def _integrate(self, dt_s):
        # Keep event timestamps at clock precision. The ODE state may use
        # float32, but its rounded step must not become the elapsed-time clock.
        clock_dt = torch.as_tensor(dt_s, device=self.device, dtype=torch.float64).reshape(-1)
        if clock_dt.numel() == 1:
            clock_dt = clock_dt.expand(self.num_envs)
        dt = clock_dt.to(dtype=self._r.dtype)
        active = clock_dt > 0
        a = self.cfg.convergence_factor
        r_ddot = a * (0.25 * a * (self._mu - self._r) - self._r_dot)
        self._r_ddot = torch.where(active[:, None, None], r_ddot, self._r_ddot)
        self._r_dot.add_(self._r_ddot * dt[:, None, None])
        self._r.add_(self._r_dot * dt[:, None, None]).clamp_(*self.cfg.mu_range)
        if self._izh is not None:
            events = self._izh.integrate(clock_dt * 1000.0)
            self._pending_spikes.add_(events.to(dtype=self._pending_spikes.dtype))
            theta, theta_dot, valid = self._izh.phase_readout()
            self._theta = torch.where(active[:, None], theta, self._theta)
            self._theta_dot = torch.where(active[:, None], theta_dot, self._theta_dot)
            self.phase_valid = torch.where(active[:, None], valid, self.phase_valid)
        else:
            theta_dot = self._omega.clone()
            if self.coupling_strength > 0:
                # Rows index receivers i, columns index held senders j.
                delta = self._held_theta[:, None, :] - self._theta[:, :, None] - self._phase_bias[None, :, :]
                theta_dot += self.coupling_strength * (
                    self.weights[None, :, :] * self._held_radius[:, None, :] * torch.sin(delta)
                ).sum(dim=-1)
            self._theta_dot = torch.where(active[:, None], theta_dot, self._theta_dot)
            self._theta.add_(self._theta_dot * dt[:, None]).remainder_(math.tau)

    @torch.no_grad()
    def _exchange(self, mask):
        if self._izh is not None:
            events = torch.where(mask[:, None], self._pending_spikes, 0)
            self._izh.deliver(events)
            self._pending_spikes.masked_fill_(mask[:, None], 0)
        else:
            self._held_theta = torch.where(mask[:, None], self._theta, self._held_theta)
            self._held_radius = torch.where(mask[:, None], self._r.sum(dim=-1) * 0.5, self._held_radius)

    @torch.no_grad()
    def foot_positions(self):
        """Return current FL/FR/RL/RR feet; this operation never advances time."""
        fr = 2 * (self._r - self.cfg.mu_range[0]) / (self.cfg.mu_range[1] - self.cfg.mu_range[0]) - 1
        x = -self.cfg.max_step_length * fr[:, :, 0] * torch.cos(self._theta)
        y = self.cfg.max_step_length * fr[:, :, 1] * torch.cos(self._theta)
        distance = torch.where(torch.sin(self._theta) > 0, self._ground_clearance, self._ground_penetration)
        z = -self._robot_height + distance * torch.sin(self._theta)
        y[:, (0, 2)] -= self.cfg.hip_length
        y[:, (1, 3)] += self.cfg.hip_length
        return torch.stack((x, y, z), dim=2)

    def map_foot_positions(self, actions):
        self.update_oscillator_states(actions)
        return self.foot_positions()

    def update_oscillator_states(self, actions):
        self.latch_actions(actions)
        self.advance(self.dt * self.decimation)
