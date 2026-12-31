"""Observations and reward corrections for the separate tonic forward task."""
import torch

from modules.lab_compat import as_torch


TONIC_GO2_TASK = "Izh-CPG-Tonic-Flat-Unitree-Go2-v1"


def physx_view(robot):
    view = getattr(robot, "root_view", None)
    if view is None:
        view = getattr(robot, "root_physx_view", None)
    if view is None:
        raise RuntimeError("The tonic Go2 task requires a live PhysX articulation view")
    return view


def _read(view, method, width):
    getter = getattr(view, method, None)
    if not callable(getter):
        raise RuntimeError(f"Missing PhysX {method} for tonic Go2 observations")
    value = as_torch(getter())
    if value.ndim != 2 or value.shape[1] != width or not value.is_floating_point():
        raise RuntimeError(f"Invalid PhysX {method}: {value.shape}, {value.dtype}")
    # PhysX can reuse the storage on its next read. Never modify that buffer.
    return value.clone()


def physx_joint_velocities(robot):
    """Map PhysX DOFs into the same order as default_joint_vel."""
    joints = _read(physx_view(robot), "get_dof_velocities", 12)
    order = getattr(robot.data, "joint_ordering", None)
    if order is not None:
        indices = as_torch(order.user_to_backend).to(device=joints.device, dtype=torch.long)
        if indices.shape != (12,):
            raise RuntimeError("Invalid Go2 joint ordering")
        joints = joints.index_select(1, indices)
    elif getattr(robot.data, "has_joint_ordering", False):
        raise RuntimeError("Go2 joint ordering is enabled but unavailable")
    return joints


def _body_frame(q, v):
    """Apply the inverse of the PhysX root rotation (unit quaternion, xyzw)."""
    xyz = q[:, :3]
    return v + 2 * torch.linalg.cross(xyz, torch.linalg.cross(xyz, v) - q[:, 3:] * v)


def tonic_observation_motion(robot):
    """Read each row after all writes, including partial auto-resets inside step().

    Do not mask rows by episode length. PPO randomizes that counter and may
    legitimately start some rows in motion. No time advance or cache writes.
    """
    view = physx_view(robot)
    q = _read(view, "get_root_transforms", 7)[:, 3:]
    velocity = _read(view, "get_root_velocities", 6)
    joints = physx_joint_velocities(robot)
    gravity = as_torch(robot.data.GRAVITY_VEC_W)
    n = len(q)
    if len(velocity) != n or len(joints) != n or gravity.shape != (n, 3):
        raise RuntimeError("Inconsistent PhysX observation batch sizes")
    valid = (q.square().sum(1) - 1).abs() < 1.e-3
    valid &= torch.isfinite(velocity).all(1) & torch.isfinite(joints).all(1) & torch.isfinite(gravity).all(1)
    if not bool(valid.all()):
        raise RuntimeError("Invalid PhysX rotation or nonfinite tonic observation")
    return (_body_frame(q, velocity[:, :3]), _body_frame(q, velocity[:, 3:]),
            _body_frame(q, gravity), joints)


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
