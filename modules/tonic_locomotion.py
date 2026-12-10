"""Reward corrections for the separately registered tonic forward task."""
import torch


TONIC_GO2_TASK = "Izh-CPG-Tonic-Flat-Unitree-Go2-v1"


def tonic_reward_terms(commands, contacts, phase, phase_valid, terminated, *, dt,
                       linear_scale, yaw_scale, contact_scale, fall_penalty):
    # The inherited exponential tracking reward pays a stationary robot.
    # Subtract its exact stationary baseline, retaining the original optimum.
    baseline = linear_scale * torch.exp(-commands[:, :2].square().sum(1) / .25)
    baseline += yaw_scale * torch.exp(-commands[:, 2].square() / .25)
    desired_contact = torch.sin(phase) <= 0
    match = (contacts.bool() == desired_contact).float().mean(1)
    # All feet permanently contacting earns zero on an ideal diagonal rhythm.
    phase_score = (2 * match - 1) * phase_valid.all(1).float()
    return {"standing_tracking_baseline": -baseline * dt,
            "phase_contact_match": contact_scale * phase_score * dt,
            "fall_penalty": -fall_penalty * terminated.float()}
