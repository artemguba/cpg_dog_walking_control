"""First-episode outcome for flat, straight, +X Go2 trials at 0.4 m/s."""
from __future__ import annotations

import math

import torch


class EpisodeMetrics:
    """Collect one vector batch. Tick 0 is the first scored action.

    Supply clean simulator telemetry after each action. A done flag means Isaac
    already reset that row, so its replacement telemetry must never be scored.
    Terminal failures latch and block later observations for that environment.
    The controller must handle its nominal startup guard BEFORE declaring an
    action unsafe. For clean controls use the paired fault's scheduled start.
    Exposure means still alive going INTO that tick, even if it then fails.

    Position is in world axes with the flat support plane at z=0. Subtract
    the fixed terrain origin before use if necessary. Velocity is in body axes.
    This height criterion cannot be used unmodified on rough terrain.
    """

    _REASONS = ("success", "reset", "nonfinite", "low_height", "tilt", "unsafe")

    def __init__(self, initial_xyz: torch.Tensor, steps: int, dt: float, start: int | torch.Tensor):
        if type(steps) is not int or steps < 1:
            raise ValueError("Require positive integer steps")
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0 or not math.isfinite(steps * dt):
            raise ValueError("Expected finite positive control period and duration")
        if (not isinstance(initial_xyz, torch.Tensor) or initial_xyz.ndim != 2 or
                initial_xyz.shape[1] != 3 or not len(initial_xyz) or not initial_xyz.is_floating_point()):
            raise ValueError("Need a non-empty floating (N,3) initial position tensor")
        self.steps, self.dt, self.tick = steps, float(dt), 0
        self.origin = initial_xyz.detach().to(torch.float64).clone()
        self.n, self.device = len(initial_xyz), initial_xyz.device
        if type(start) is int:
            if not 0 <= start < steps:
                raise ValueError("Require 0 <= start < steps")
            self.start = torch.full((self.n,), start, device=self.device, dtype=torch.long)
        elif (isinstance(start, torch.Tensor) and start.dtype == torch.long
              and start.device == self.device and start.shape == (self.n,)):
            # One validation at setup. No host checks in the measurement loop.
            if ((start < 0) | (start >= steps)).any().item():
                raise ValueError("Require 0 <= start < steps in each environment")
            self.start = start.clone()
        else:
            raise ValueError("Require scalar int start or same-device int64 (N,) start")
        self.code = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.code.masked_fill_(initial_xyz[:, 2] < .16, 3)
        self.code.masked_fill_(~torch.isfinite(initial_xyz).all(1), 2)
        self.attempted = torch.zeros_like(self.code)
        self.samples = torch.zeros_like(self.code)
        self.progress = self.origin.new_zeros(self.n)
        self.lateral = torch.zeros_like(self.progress)
        self.error_sq = torch.zeros_like(self.progress)
        self.min_z = self.origin[:, 2].clone()
        self.min_up = self.origin.new_ones(self.n)

    @torch.no_grad()
    def update(self, xyz, vxy, upright, done, unsafe):
        """One post-step sample per environment. No tensor reads on the host."""
        if self.tick >= self.steps:
            raise RuntimeError("Too many control ticks")
        for label, x, shape, flag in (
            ("xyz", xyz, (self.n, 3), False), ("vxy", vxy, (self.n, 2), False),
            ("upright", upright, (self.n,), False), ("done", done, (self.n,), True),
            ("unsafe", unsafe, (self.n,), True),
        ):
            if (not isinstance(x, torch.Tensor) or x.device != self.device or x.shape != shape
                    or not (x.dtype == torch.bool if flag else x.is_floating_point())):
                raise ValueError(f"{label} must be a {'bool' if flag else 'floating'} {shape} tensor on {self.device}")
        active = self.code == 0
        err = (vxy[:, 0].double() - .4).square() + vxy[:, 1].double().square()
        dx = xyz[:, 0] - self.origin[:, 0]
        dy = (xyz[:, 1] - self.origin[:, 1]).abs()
        z = xyz[:, 2]
        total = self.error_sq + err
        finite = (torch.isfinite(total) & torch.isfinite(dx) & torch.isfinite(dy)
                  & torch.isfinite(z) & torch.isfinite(upright))
        use = active & ~done & finite
        self.attempted += active
        self.samples += use
        self.error_sq = torch.where(use, total, self.error_sq)
        self.progress = torch.where(use, dx, self.progress)
        self.lateral = torch.where(use, torch.maximum(self.lateral, dy), self.lateral)
        self.min_z = torch.where(use, torch.minimum(self.min_z, z), self.min_z)
        self.min_up = torch.where(use, torch.minimum(self.min_up, upright), self.min_up)
        # Later entries take precedence on simultaneous failures. On reset
        # neither the returned pose nor the reset guard describes the last step.
        self.code.masked_fill_(active & unsafe, 5)
        self.code.masked_fill_(active & (upright < .3), 4)
        self.code.masked_fill_(active & (z < .16), 3)
        self.code.masked_fill_(active & ~finite, 2)
        self.code.masked_fill_(active & done, 1)
        self.tick += 1

    def rows(self) -> list[dict]:
        """Single host transfer of the finished batch. Null denotes no sample."""
        if self.tick != self.steps:
            raise RuntimeError(f"Incomplete run: {self.tick}/{self.steps} ticks")
        rmse = (self.error_sq / self.samples.clamp_min(1)).sqrt()
        values = torch.stack((self.code, self.attempted, self.samples, self.progress,
                              self.lateral, rmse, self.min_z, self.min_up, self.start), dim=1)
        out = []
        # Allow micrometre-scale roundoff at inclusive float32 thresholds.
        eps = 1e-6
        for i, (code, attempted, samples, dx, dy, error, z, up, start) in enumerate(values.cpu().tolist()):
            reason = self._REASONS[int(code)]
            if not code:
                if dx + eps < .8 * .4 * self.steps * self.dt:
                    reason = "progress"
                elif dy > 1. + eps:
                    reason = "lateral"
                elif error > .35 + eps:
                    reason = "tracking"
            out.append({
                "env_id": i, "success": reason == "success", "reason": reason,
                "exposure": attempted > start, "start_tick": int(start), "steps": int(attempted),
                "samples": int(samples), "duration_s": attempted * self.dt,
                "failure_tick": int(attempted) - 1 if code and attempted else None,
                "progress_m": dx if samples else None, "max_abs_dy_m": dy if samples else None,
                "rmse_m_s": error if samples else None, "min_height_m": z if math.isfinite(z) else None,
                "min_upright": up if samples else None,
            })
        return out
