"""Explicit input intervention for diagnosis; never a replacement neural oscillator."""
import math

import torch


def current_to_policy_action(current, *, current_gain, omega_range, action_scale):
    """Invert the existing policy -> omega -> tonic-current mapping.

    h, g, neuron equations, weights and the standing guard are unchanged.
    The returned scalar replaces only the four drive actions in a labelled probe.
    """
    lower, upper = omega_range
    if not all(math.isfinite(value) for value in (current, current_gain, lower, upper, action_scale)):
        raise ValueError("Drive probe parameters must be finite")
    if current < 0 or current_gain <= 0 or action_scale <= 0 or lower < 0 or upper <= lower:
        raise ValueError("Invalid tonic-current mapping")
    omega = current / current_gain
    if not lower <= omega <= upper:
        raise ValueError("Requested current is outside the controller's existing omega range")
    return (2. * (omega - lower) / (upper - lower) - 1.) / action_scale


def apply_drive_probe(actions, action_value):
    if actions.ndim != 2 or actions.shape[1] < 12:
        raise ValueError("A batch with at least twelve policy actions is required")
    if not torch.isfinite(actions).all() or not math.isfinite(action_value):
        raise ValueError("Do not mask nonfinite policy actions with a drive probe")
    result = actions.clone()
    result[:, 8:12] = action_value
    return result
