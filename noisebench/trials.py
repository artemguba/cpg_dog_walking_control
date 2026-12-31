"""First-episode evaluation on one vectorized scene. No Kit imports."""
from __future__ import annotations

import math
import numpy as np
import torch

from modules.lab_compat import as_torch
from .bridge import position
from .metrics import EpisodeMetrics
from .sensors import DT, cases, starts


def phase_at_fault(contacts, start):
    """Use only the last two FL touchdowns observed no later than action start."""
    c = np.asarray(contacts[:start + 1], dtype=bool)
    if len(c) <= start:
        return None
    edges = np.flatnonzero(c[1:] & ~c[:-1]) + 1
    if len(edges) < 2:
        return None
    age, period = start - edges[-1], edges[-1] - edges[-2]
    if age > 1.5 * period or period < 3:
        return None
    return float((math.tau * age / period) % math.tau)


def contacts(base):
    forces = as_torch(base._contact_sensor.data.net_forces_w)[:, base._feet_ids]
    if forces.shape != (base.num_envs, 4, 3):
        raise RuntimeError("Bad foot force shape")
    return torch.linalg.vector_norm(forces, dim=-1) > 1.


@torch.no_grad()
def evaluate(env, actor, output, meta, save_n=2):
    """Strict success includes no post-startup guard. Also score walking alone."""
    n, steps, profile = env.n, meta["steps"], meta["profile"]
    names = cases(profile)
    schedule = starts(n, env.seed, profile, env.device)
    m = min(n, save_n)
    records, hashes = [], None
    for case in names:
        obs, features = env.scenario(case, schedule).reset()
        current = (env.initial_robot, env.initial_core)
        if hashes is None:
            hashes = current
        elif current != hashes:
            raise RuntimeError(f"Unpaired initialization for {case.name}")
        state = actor.initial(n) if actor is not None else None
        origin = position(env.base)
        if not torch.isfinite(origin).all():
            raise RuntimeError("Initial pose or ground scan invalid")
        strict = EpisodeMetrics(origin, steps, DT, schedule)
        walking = EpisodeMetrics(origin, steps, DT, schedule)
        feet = torch.empty((steps + 1, n, 4), dtype=torch.bool, device=env.device)
        feet[0] = contacts(env.base)
        ages = torch.empty((steps, n), dtype=torch.int32, device=env.device)
        guards = torch.empty_like(ages, dtype=torch.bool)
        timeouts = torch.empty_like(guards)
        traces = {}
        def track(key, value):
            if not m:
                return
            if key not in traces:
                traces[key] = value.new_empty((steps, m, *value.shape[1:]))
            traces[key][k].copy_(value[:m])
        for k in range(steps):
            ages[k] = env.stream.age
            track("packet", env.packet)
            track("received", env.received)
            track("rhythm", features)
            if actor is not None:
                action, _, state = actor(obs, state, features)
            else:
                action = env.policy(obs)
            track("action_raw", action)
            obs, features, _, done = env.step(action)
            if actor is not None:
                state = actor.reset(state, done)
            guards[k] = env.guard
            timeouts[k] = env.phase_timeout
            feet[k+1] = contacts(env.base)
            xyz = position(env.base)
            outside = torch.zeros_like(done)
            if meta["terrain"] == "rough":
                outside = ((xyz[:, :2] - origin[:, :2]).abs() > 19.).any(1)
            strict.update(xyz, env.vxy, env.up, done, env.guard | outside)
            walking.update(xyz, env.vxy, env.up, done, outside)
            track("position_post", xyz)
            track("upright_post", env.up)
            track("vxy_post", env.vxy)
            track("action_applied", env.applied)
            if env.input_current is not None and m:
                track("fl_current", env.input_current)
        foot, age, guard, timeout = (a.cpu().numpy() for a in (feet, ages, guards, timeouts))
        rows, walking_rows = strict.rows(), walking.rows()
        for row, other in zip(rows, walking_rows, strict=True):
            i, onset = row["env_id"], row["start_tick"]
            samples = row["samples"]
            past = foot[:samples+1, i]
            touchdowns = (past[1:] & ~past[:-1]).sum(0)
            if case.hold:
                expected = np.arange(steps) - onset + 1
                expected[(expected <= 0) | (expected > case.hold)] = 0
                if not np.array_equal(age[:, i], expected):
                    raise RuntimeError("Packet timing failure")
            row.update(scenario=case.name, walking_success=other["success"],
                       walking_samples=other["samples"],
                       walking_reason=other["reason"], walking_steps=other["steps"],
                       touches=touchdowns.tolist(),
                       phase_fl_rad=phase_at_fault(past[:, 0], onset) if row["exposure"] else None,
                       stale_packets=int(np.count_nonzero(age[:row["steps"], i])),
                       invalid_substep_ticks=int(timeout[:other["steps"], i].sum()),
                       guarded_ticks=int(guard[:other["steps"], i].sum()))
            records.append(row)
        np.savez_compressed(output / (case.name + ".npz"),
                            **{k: v.cpu().numpy() for k, v in traces.items()},
                            feet=foot, ages=age, guard=guard, substep_timeout=timeout,
                            start_tick=schedule.cpu().numpy(),
                            strict_samples=np.array([r["samples"] for r in rows]),
                            strict_steps=np.array([r["steps"] for r in rows]),
                            walking_samples=np.array([r["samples"] for r in walking_rows]))
        print(case.name, "success", sum(r["success"] for r in rows), "/", n,
              "reached onset", sum(r["exposure"] for r in rows), flush=True)
    return dict(meta, schema=1, initial_robot=hashes[0], initial_core=hashes[1],
                scenario_names=[c.name for c in names], rows=records, complete=True)
