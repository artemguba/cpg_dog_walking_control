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


@torch.no_grad()
def verify_go2_kinematics(cpg, data, joint_ids, foot_ids):
    """Check one live Go2 frame after a physics tick, without moving the robot.

    Compare FK of *measured* joints to the four measured foot origins. Comparing
    post-reflex joints to a pre-reflex target would measure a different quantity.
    Inputs use Isaac Lab 3 xyzw quaternions and the named articulation indices.
    """
    base = as_torch(data.root_pos_w)[:4]
    n = len(base)
    feet = as_torch(data.body_pos_w)[:n, foot_ids]
    quaternion = as_torch(data.root_quat_w)[:n].repeat_interleave(4, dim=0)
    local = _body_frame(quaternion, (feet - base[:, None]).reshape(-1, 3)).reshape(n, 4, 3)
    # Go2 base -> hip origins, FL FR RL RR. The lateral hip -> thigh
    # displacement (+/- 95.5 mm) is already included by the controller FK.
    hips = base.new_tensor([[.1934, .0465, 0.], [.1934, -.0465, 0.],
                            [-.1934, .0465, 0.], [-.1934, -.0465, 0.]])
    joints = as_torch(data.joint_pos)[:n, joint_ids].reshape(n, 3, 4).transpose(1, 2)
    fk = cpg.compute_forward_kinematics(joints)
    error = torch.linalg.vector_norm(local - hips - fk, dim=-1).max()

    # Fixed-action rollouts have no lateral drive. Probe both directions
    # analytically without changing the CPG, episode, reflex or motor targets.
    nominal_y = base.new_tensor([.0955, -.0955, .0955, -.0955])
    goals = base.new_zeros((2, 4, 3))
    goals[:, :, 1] = nominal_y + base.new_tensor([[-.03], [.03]])
    goals[:, :, 2] = -.30
    recovered = cpg.compute_forward_kinematics(cpg.compute_inverse_kinematics(goals))
    probe = torch.linalg.vector_norm(recovered - goals, dim=-1).max()
    # Also check the generator, since an FK/IK pair can share a sign error.
    radius = cpg._r[:n, :, 1]
    lo, hi = cpg.cfg.mu_range
    dy = cpg.cfg.max_step_length * (2 * (radius - lo) / (hi - lo) - 1) * torch.cos(cpg._theta[:n])
    offset = (cpg.foot_positions()[:n, :, 1] - dy - nominal_y).abs().max()
    if not bool((error < 5e-4) & (probe < 1e-5) & (offset < 1e-5)):
        raise RuntimeError(f"Go2 foot geometry mismatch (m): FK={error.item():.6g}, "
                           f"lateral IK={probe.item():.6g}, CPG offset={offset.item():.6g}")
    print(f"[CPG] Go2 foot geometry verified (FL FR RL RR, +Y left): "
          f"max FK error {error.item() * 1000:.4f} mm, lateral IK +/-30 mm OK", flush=True)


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
