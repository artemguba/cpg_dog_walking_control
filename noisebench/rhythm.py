"""Go2 rhythm state. The optional afferent current is applied in bridge.py.

One policy interval is four 5 ms frames. Phase order is FL, FR, RL, RR.
The phase comparison uses the repo's continuous K4 oscillator at 3.2 Hz
(312.5 ms, near the 310.9–319.2 ms pre-pulse intervals in theory.py).
This is a fixed nominal choice, not a per-trial fit. At radius 1.5 and
gain 2/s the linearized transverse decay rate is 4/s for normalized K4.
At h=g=5 ms its Euler multiplier is 0.98. In exact trot the angular
velocity is constant. The Izh conductance gain has different units.
"""
from __future__ import annotations

import math

import torch

from modules.cpg import CPGCfg
from modules.izh_neurons import IzhConfig
from modules.multiclock_cpg import MultiClockCPG


FRAME_S = .005
PHASE_HZ = 3.2
TONIC_CURRENT = 5.


class Rhythm:
    """Call reset on all rows before use, then reset only completed rows.

    Fixed phase initialization is immediately available. Izh requires two
    measured A-burst onsets on *each* leg. Invalid rows are entirely masked.
    Replication assumes identical device, batch size, seed and reset schedule.
    No GRU/SNN baseline gets clock, phase or episode-age signals here.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, kind, n, device, seed, live):
        if kind not in ("izh", "phase", "gru", "snn"):
            raise ValueError(f"Unknown rhythm type: {kind!r}")
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative signed 64-bit integer")
        if type(live) is not bool:
            raise TypeError("live must be bool")
        self.kind, self.n, self.device = kind, n, torch.device(device)
        self.cpg = None
        if kind in ("gru", "snn"):
            return
        izh = kind == "izh"
        if izh and live and self.device.type != "cuda":
            raise ValueError("Live Izh requires a CUDA device")
        cfg = CPGCfg()
        cfg.use_fixed_initialization = True
        cfg.hip_y_left_sign = 1
        cfg.hip_length = .0955
        cfg.fixed_ground_clearance = .05
        cfg.fixed_ground_penetration = .005
        cfg.fixed_robot_height = .30
        self.cpg = MultiClockCPG(
            device=self.device, num_envs=n, backend=kind, config=cfg, topology="full",
            coupling_strength=.1 if izh else 2., dt=FRAME_S, decimation=4,
            h_s=.00005 if izh else FRAME_S, g_s=.0001 if izh else FRAME_S,
            izh_config=IzhConfig(seed=seed) if izh else None,
        )
        self.device = self.cpg._r.device
        self.cpg.phase_valid.zero_()
        if izh and live:
            from intels00.fast.live import enable_live, verify_live
            verify_live(self.cpg, engine="cuda")
            enable_live(self.cpg, engine="cuda")

    @torch.inference_mode(False)
    @torch.no_grad()
    def reset(self, ids):
        if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long:
            raise TypeError("ids must be a LongTensor")
        if self.cpg is None or ids.numel() == 0:
            return
        ids = torch.unique(ids.reshape(-1).to(self.device), sorted=True)
        if bool(((ids < 0) | (ids >= self.n)).any()):
            raise IndexError("Environment index out of range")
        cpg = self.cpg
        # The stock reset draws (then overwrites) random footprint parameters
        # even in fixed mode. Keep the physics / policy RNG streams unchanged.
        # Izh has its own seeded torch.Generator, intentionally not restored.
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            cpg.reset(ids)
        cpg._mu[ids] = 1.5
        if self.kind == "izh":
            cpg._omega[ids] = TONIC_CURRENT / cpg._izh.cfg.current_gain
            cpg._izh.current[ids] = TONIC_CURRENT
        else:
            cpg._omega[ids] = math.tau * PHASE_HZ

    @torch.no_grad()
    def read(self):
        if self.cpg is None:
            return torch.zeros((self.n, 8), device=self.device, dtype=torch.float32)
        theta = self.cpg._theta
        valid = self.cpg.valid & torch.isfinite(theta).all(dim=1)
        features = torch.cat((theta.sin(), theta.cos()), dim=1)
        return torch.where(valid[:, None], features, 0.)

    @torch.inference_mode(False)
    @torch.no_grad()
    def advance(self):
        guard = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        if self.cpg is not None:
            for _ in range(4):
                guard.logical_or_(~self.cpg.valid)
                self.cpg.advance(FRAME_S)
        return guard
