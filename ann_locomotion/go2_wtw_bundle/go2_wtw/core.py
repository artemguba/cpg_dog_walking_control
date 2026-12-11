"""Walk These Ways gait mathematics, independent of Isaac Lab.

Ported from the authors' walk-these-ways repository (MIT license), commit
0e7236bdc81ce855cbe3d70345a7899452bdeb1c. See THIRD_PARTY_NOTICES.txt.
All four-foot tensors use FL, FR, RL, RR order. Contact rewards retain the
authors' negative sign: use positive reward weights for these functions.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch


FOOT_NAMES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
GAIT_NAMES = ("trot", "pace", "bound", "pronk")
# [theta, phi, psi], matching scripts/play.py with pacing_offset=False.
GAIT_PARAMETERS = {
    "trot": (0.5, 0.0, 0.0),
    "pace": (0.0, 0.0, 0.5),
    "bound": (0.0, 0.5, 0.0),
    "pronk": (0.0, 0.0, 0.0),
}
COMMAND_DIM = 10


class GaitTargets(NamedTuple):
    raw_phase: torch.Tensor
    warped_phase: torch.Tensor
    desired_contact: torch.Tensor
    clock: torch.Tensor


def foot_phases(phase: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
    """Apply the authors' pacing_offset=False phase convention.

    phase has shape (...,), parameters (..., 3); result is (..., 4).
    theta controls diagonals, phi the front pair, psi the left pair.
    """
    theta, phi, psi = parameters.unbind(dim=-1)
    offsets = torch.stack((theta + phi + psi, phi, psi, theta), dim=-1)
    return torch.remainder(phase.unsqueeze(-1) + offsets, 1.0)


def _broadcast_foot_parameter(value, phases: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(value, device=phases.device, dtype=phases.dtype)
    if value.ndim == phases.ndim - 1:
        value = value.unsqueeze(-1)
    return value


def warp_phases(phases: torch.Tensor, duty_factor: torch.Tensor) -> torch.Tensor:
    """Map stance to [0,.5) and swing to [.5,1), as in WTW.

    The caller must keep duty_factor strictly between zero and one.
    This tensor-only function performs no device synchronization.
    """
    duty = _broadcast_foot_parameter(duty_factor, phases)
    raw = torch.remainder(phases, 1.0)
    return torch.where(raw < duty, raw * (0.5 / duty), 0.5 + (raw - duty) * (0.5 / (1.0 - duty)))


def contact_probabilities(warped_phase: torch.Tensor, kappa: float = 0.07) -> torch.Tensor:
    """The authors' Gaussian-CDF contact smoothing expression.

    kappa is the Normal distribution's standard deviation, not its variance.
    The wrapped sum is intentional and matches _step_contact_targets.
    """
    if kappa <= 0.0:
        raise ValueError("kappa must be positive.")
    p = torch.remainder(warped_phase, 1.0)
    inv_scale = 1.0 / (kappa * math.sqrt(2.0))

    def cdf(x):
        return 0.5 * (1.0 + torch.erf(x * inv_scale))

    return cdf(p) * (1.0 - cdf(p - 0.5)) + cdf(p - 1.0) * (1.0 - cdf(p - 1.5))


def gait_targets(
    phase: torch.Tensor, parameters: torch.Tensor, duty_factor: torch.Tensor, kappa: float = 0.07
) -> GaitTargets:
    raw = foot_phases(phase, parameters)
    warped = warp_phases(raw, duty_factor)
    return GaitTargets(raw, warped, contact_probabilities(warped, kappa), torch.sin(2.0 * math.pi * warped))


def contact_force_reward(
    force_magnitudes: torch.Tensor, desired_contact: torch.Tensor, sigma: float = 100.0
) -> torch.Tensor:
    """WTW shaped force reward in [-1, 0], averaged over four feet."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive.")
    return (-(1.0 - desired_contact) * (1.0 - torch.exp(-force_magnitudes.square() / sigma))).mean(dim=-1)


def contact_velocity_reward(
    speed_magnitudes: torch.Tensor, desired_contact: torch.Tensor, sigma: float = 10.0
) -> torch.Tensor:
    """WTW shaped velocity reward in [-1, 0], including vertical speed."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive.")
    return (-desired_contact * (1.0 - torch.exp(-speed_magnitudes.square() / sigma))).mean(dim=-1)


def clearance_penalty(
    raw_phase: torch.Tensor,
    desired_contact: torch.Tensor,
    foot_height: torch.Tensor,
    swing_height: torch.Tensor,
    foot_radius: float = 0.02,
) -> torch.Tensor:
    """WTW triangular swing-height cost (positive, summed over feet).

    The source uses RAW phases here, not duration-warped clock phases.
    Its published training recipe fixes the duty factor to .5, as does our
    default. foot_height is foot-body-center height above the flat plane.
    """
    height_command = _broadcast_foot_parameter(swing_height, raw_phase)
    triangle = 1.0 - torch.abs(1.0 - torch.clamp(raw_phase * 2.0 - 1.0, 0.0, 1.0) * 2.0)
    target_height = height_command * triangle + foot_radius
    return ((target_height - foot_height).square() * (1.0 - desired_contact)).sum(dim=-1)


def aggregate_reward(
    positive_rate: torch.Tensor,
    negative_rate: torch.Tensor,
    dt: float,
    sigma_negative: float = 0.02,
) -> torch.Tensor:
    """WTW positive * exp(negative / sigma), adapted to Lab reward rates.

    WTW first multiplies individual reward scales by dt. Lab instead
    multiplies the final reward term by dt. Returning a RATE here therefore
    keeps dt inside the exponent and leaves the single final dt to Lab.
    The caller must supply nonnegative positive_rate and nonpositive
    negative_rate; both tensors have shape (num_envs,).
    """
    if dt <= 0.0 or sigma_negative <= 0.0:
        raise ValueError("dt and sigma_negative must be positive.")
    return positive_rate * torch.exp(negative_rate * dt / sigma_negative)
