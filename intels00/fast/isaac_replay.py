"""Fixed-action tonic replay, driven by the real Isaac physics callbacks.

Only the controller outputs consumed by Go2 and the first-episode recorder are
replayed. This is not a resumable neural state or a closed-loop controller.
"""
from contextlib import contextmanager
import time

import numpy as np
import torch

from modules.lab_compat import as_torch


def verify_reset(robot, actual, observed, diagnostics):
    """Extra audit for paired runs, reusing the single PhysX read in _rest_velocity."""
    state = as_torch(robot.data.default_root_state)
    _sync(state.device)
    if state.shape != (len(actual), 13) or bool((state[:, 7:] != 0).any()):
        raise RuntimeError("Verified reset requires a stationary default root")
    audit = {"physx_initial_root_velocity_w": actual}
    for key, cached in (("root_lin_vel_b", observed[:, :3]), ("root_ang_vel_b", observed[:, 3:])):
        diagnostics["cached_" + key + "_max_abs"] = float(np.abs(cached).max())
        audit["cached_initial_" + key] = cached
    return audit


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def joint_targets(base):
    """The actual 12 joint position targets sent to the articulation."""
    values = getattr(base, "_processed_actions", None)
    if (not isinstance(values, torch.Tensor) or values.shape != (base.num_envs, 12)
            or not values.is_floating_point() or values.device != base.cpg._r.device):
        raise RuntimeError("Expected 12 floating-point Go2 joint targets per environment")
    return values


@contextmanager
def replay(cpg, frames, engine, dt, diagnostics, *, plan_dir=None):
    """Replace advance only after reset, and restore hooks on all exits.

    The first advance happens after the task has scaled and latched the first
    action, and after the first motor command. Precompute from that exact
    state. Each call then publishes the end-of-tick state for the next tick.
    """
    core, clock = cpg._izh, cpg.clock
    ticks = clock._duration_ticks(dt, "physics_dt")
    original_reset = cpg.reset
    saved = {k: vars(cpg)[k] for k in ("advance", "reset") if k in vars(cpg)}
    frame = 0
    active = None
    changed = torch.zeros(cpg.num_envs, dtype=torch.bool, device=cpg.device)
    inputs, outputs = (), ()

    def reset(ids):
        nonlocal active
        # Isaac may reset a terminated environment while its peers continue.
        # Its new episode must never receive the old episode's trajectory.
        if active is None:
            active = torch.ones_like(changed)
        active[ids] = False
        original_reset(ids)

    def advance(duration_s):
        nonlocal frame, inputs, outputs
        if duration_s != dt or frame >= frames:
            raise RuntimeError("Unexpected replay interval or physics callback")
        if frame == 0:
            inputs = (core.current.clone(), cpg._mu.clone())
            _sync(cpg.device)
            start = time.monotonic()
            if plan_dir is None:
                from .precompute_cpg import precompute
                plan = precompute(cpg, frames, engine)
                timing = "precompute_wall_s"
            else:
                from .plan_store import load_plan
                plan = load_plan(cpg, frames, engine, plan_dir)
                timing = "plan_load_wall_s"
            _sync(cpg.device)
            diagnostics[timing] = time.monotonic() - start
            outputs = (
                (cpg._r, plan.r), (cpg._r_dot, plan.r_dot), (cpg._r_ddot, plan.r_ddot),
                (cpg._theta, plan.theta), (cpg._theta_dot, plan.theta_dot),
                (cpg.phase_valid, plan.phase_valid), (core.last_onset_ms, plan.last_onset_ms),
                (core.period_ms, plan.period_ms), (core.numerical_failure, plan.numerical_failure),
                (clock.integration_count, plan.integration_count), (clock.delivery_count, plan.delivery_count),
            )
            for dst, src in outputs:
                if src.shape != (frames, *dst.shape) or src.device != dst.device or src.dtype != dst.dtype:
                    raise RuntimeError("Replay buffers do not match the live controller")
        # No per-step device synchronization. Any input change invalidates
        # the entire cell before writing results.
        diverged = (core.current != inputs[0]).any(1) | (cpg._mu != inputs[1]).any((1, 2))
        changed.logical_or_(diverged if active is None else diverged & active)
        for dst, src in outputs:
            if active is None:
                dst.copy_(src[frame])
            else:
                mask = active.view(-1, *([1] * (dst.ndim - 1)))
                torch.where(mask, src[frame], dst, out=dst)
        frame += 1
        if active is None:
            clock.ticks.fill_(frame * ticks)
        else:
            clock.ticks.masked_fill_(active, frame * ticks)

    cpg.advance, cpg.reset = advance, reset
    try:
        yield
        if bool(changed.any()):
            raise RuntimeError("Replay requires constant current and amplitude throughout the first episode")
    finally:
        # Do not keep bound methods (and their GPU tensors) in a reference
        # cycle after replacing this controller with the next cell's CPG.
        del cpg.advance, cpg.reset
        vars(cpg).update(saved)
