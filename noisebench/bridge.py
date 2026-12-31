"""Policy boundary and telemetry shared by the Isaac runner and CPU contract tests."""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

from modules.lab_compat import as_torch
from modules.tonic_locomotion import physx_view, tonic_observation_motion
from .actors import Actor
from .sensors import DT, WARMUP, SensorStream, observation45
from .rhythm import Rhythm

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def joint_order(names, device):
    if len(names) != 12 or set(names) != set(JOINTS):
        raise ValueError(f"Expected named Go2 joints, got {names}")
    return torch.tensor([list(names).index(j) for j in JOINTS], device=device)


def digest(*values):
    h = hashlib.sha256()
    for x in values:
        a = x.detach().contiguous().cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite initial state")
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read_robot(base, order):
    robot = base._robot
    v, omega, g, dq = tonic_observation_motion(robot)
    q = as_torch(robot.data.joint_pos) - as_torch(robot.data.default_joint_pos)
    dq = dq - as_torch(robot.data.default_joint_vel)
    packet = torch.cat((omega, g, q.index_select(1, order), dq.index_select(1, order)), 1)
    return packet, v[:, :2], -g[:, 2]


def position(base):
    p = as_torch(base._robot.data.root_pos_w).clone()
    if hasattr(base, "_noise_ground"):
        # Height rays are used only by the evaluator. Neither policy sees the terrain.
        hits = as_torch(base._noise_ground.data.ray_hits_w)
        dist = (hits[..., :2] - p[:, None, :2]).square().sum(-1)
        dist.masked_fill_(~torch.isfinite(hits).all(-1), torch.inf)
        nearest, near = dist.min(1)
        ground = hits[..., 2].gather(1, near[:, None]).squeeze(1)
        p[:, 2] -= ground.masked_fill(nearest > .15**2, torch.nan)
    return p


def check_reset(base, packet, velocity):
    robot = base._robot
    raw = as_torch(physx_view(robot).get_root_velocities())
    if (raw.shape != (len(packet), 6) or torch.any(raw != 0)
            or not torch.allclose(packet[:, 3:6], packet.new_tensor([0., 0., -1.]).expand(len(packet), 3),
                                  atol=1e-5, rtol=0)):
        raise RuntimeError("Go2 must start upright and at rest")
    if (not torch.isfinite(packet).all() or torch.any(velocity != 0)
            or torch.any(packet[:, :3] != 0) or torch.any(packet[:, 18:] != 0)
            or torch.any(packet[:, 6:18].abs() > 1e-5)):
        raise RuntimeError("Expected finite nominal Go2 pose and zero velocities at eval reset")
    expected = base._commands.new_tensor([.4, 0., 0.]).expand_as(base._commands)
    if not torch.allclose(base._commands, expected):
        raise RuntimeError("Wrong speed command")
    return digest(as_torch(robot.data.root_pos_w), as_torch(robot.data.root_quat_w),
                  packet, raw, base._commands)


def kick(base, mask):
    """Add +0.2 m/s to world Y after the k observation and before physics."""
    ids = mask.nonzero().flatten()
    if ids.numel():
        robot = base._robot
        vel = as_torch(physx_view(robot).get_root_velocities()).index_select(0, ids)
        vel[:, 1] += .2
        robot.write_root_velocity_to_sim(vel, env_ids=ids)


class Matched:
    """Direct Go2 policy. The 45 inputs never include contact or true velocity."""
    def __init__(self, base, kind, seed, live, feedback=0.):
        self.base, self.kind, self.seed = base, kind, seed
        self.n, self.device = base.num_envs, base.device
        self.order = joint_order(base._robot.joint_names, self.device)
        self.inverse = self.order.argsort()
        self.rhythm = Rhythm(kind, self.n, self.device, seed, live)
        self.feedback = feedback
        self.previous = torch.zeros(self.n, 12, device=self.device)
        self.has_rhythm = kind in ("izh", "phase")

    def scenario(self, case, starts, robust=False, training=False):
        self.case, self.starts = case, starts
        self.robust, self.training = robust, training
        return self

    def _observe(self):
        self.packet, self.vxy, self.up = read_robot(self.base, self.order)
        self.received = self.stream.sample(self.packet)
        self.features = self.rhythm.read()
        return observation45(self.received, self.base._commands, self.previous), self.features

    @torch.no_grad()
    def reset(self):
        seed_all(self.seed)
        self.stream = SensorStream(self.case, self.starts, self.seed, self.robust)
        self.base.reset()
        as_torch(self.base.episode_length_buf).zero_()
        self.previous.zero_()
        if self.kind == "izh":
            self.rhythm.cpg._izh.generator.manual_seed(self.seed)
        self.rhythm.reset(torch.arange(self.n, device=self.device))
        self.ages = torch.zeros_like(self.starts)
        obs = self._observe()
        if not self.training:
            self.initial_robot = check_reset(self.base, self.packet, self.vxy)
            self.initial_core = digest(self.rhythm.cpg._izh.v if self.kind == "izh" else self.features)
        return obs

    @torch.no_grad()
    def step(self, raw):
        if raw.shape != (self.n, 12) or not torch.isfinite(raw).all():
            raise ValueError("Invalid joint command")
        ready = self.ages >= WARMUP
        self.guard = ready & ~Actor.rhythm_valid(self.features) if self.has_rhythm else torch.zeros_like(ready)
        u = torch.tanh(raw).masked_fill((~ready | self.guard)[:, None], 0.)
        self.applied = u
        self.input_current = None
        if self.kind == "izh":
            # Optional mechanistic ablation. Use measured FL hip deflection only.
            # Both cells receive the same input. No access to clean q or the dropout mask.
            core = self.rhythm.cpg._izh
            core.current.fill_(5.)
            core.current[:, 0] += self.feedback * (self.received[:, 6] / .25).tanh()
            self.input_current = core.current[:, 0].clone()
        if self.case.kick:
            kick(self.base, self.stream.k - 1 == self.starts)
        _, reward, terminated, truncated, _ = self.base.step(u.index_select(1, self.inverse))
        done = as_torch(terminated).reshape(-1).bool() | as_torch(truncated).reshape(-1).bool()
        # A phase can briefly time out and recover between two policy ticks.
        # Log it separately: matched controllers publish only at 50 Hz.
        self.phase_timeout = self.rhythm.advance() & ready
        self.rhythm.reset(done.nonzero().flatten())
        self.ages = torch.where(done, 0, self.ages + 1)
        self.previous = u.masked_fill(done[:, None], 0.)
        if self.training:
            self.stream.reset(done)
        # Eval only scores first episodes. Keep the fault clock running for
        # dead rows, which are irreversibly masked in EpisodeMetrics.
        obs, features = self._observe()
        return obs, features, as_torch(reward).reshape(-1), done


class Tonic:
    """Checkpoint-compatible 88/20 lane. Only the first 30 channels are corrupted."""
    def __init__(self, env, policy, seed):
        self.env, self.base, self.policy, self.seed = env, env.unwrapped, policy, seed
        self.n, self.device = self.base.num_envs, self.base.device

    def scenario(self, case, starts):
        self.case, self.starts = case, starts
        return self

    def _observe(self, obs):
        from .sensors import tonic_observation
        self.packet = obs["policy"][:, :30].clone()
        if self.case.name == "encoder":
            # Retain the original checkpoint ordering while perturbing the
            # same physical joint as the leg-major matched45 experiment.
            i = 6 + list(self.base._robot.joint_names).index("FL_hip_joint")
            branch = obs.clone() if hasattr(obs, "clone") else obs.copy()
            branch["policy"] = obs["policy"].clone()
            if i != 6:
                branch["policy"][:, [6, i]] = obs["policy"][:, [i, 6]]
            noisy = tonic_observation(branch, self.stream)
            if i != 6:
                noisy["policy"][:, [6, i]] = noisy["policy"][:, [i, 6]]
        else:
            noisy = tonic_observation(obs, self.stream)
        self.received = noisy["policy"][:, :30]
        theta = self.base.cpg._theta
        self.features = torch.cat((theta.sin(), theta.cos()), 1).masked_fill(~self.base.cpg.valid[:, None], 0.)
        return noisy, self.features

    def reset(self):
        from intels00.isaac import _rest_velocity
        seed_all(self.seed)
        self.stream = SensorStream(self.case, self.starts, self.seed)
        self.base.cpg._izh.generator.manual_seed(self.seed)
        obs, _ = self.env.reset()
        as_torch(self.base.episode_length_buf).zero_()
        rest, *_ = _rest_velocity(self.base._robot, self.n, obs)
        if hasattr(self.policy, "reset"):
            self.policy.reset(torch.ones_like(self.starts, dtype=torch.bool))
        self.t = 0
        self.initial_robot = check_reset(self.base, obs["policy"][:, :30], rest[:, :2])
        self.initial_core = digest(self.base.cpg._izh.v, self.base.cpg._izh.u)
        return self._observe(obs)

    def step(self, action):
        if self.case.kick:
            kick(self.base, self.starts == self.t)
        failed = torch.zeros_like(self.starts, dtype=torch.bool)
        original = self.base._apply_action
        frames = 0

        def sample():
            nonlocal frames
            original()
            failed.logical_or_(~self.base._command_valid)
            frames += 1

        self.base._apply_action = sample
        try:
            obs, reward, done, _ = self.env.step(action)
        finally:
            self.base._apply_action = original
        if frames != 4:
            raise RuntimeError("Unexpected physics decimation")
        self.guard = failed & (self.t >= WARMUP)
        self.phase_timeout = self.guard
        self.applied = self.base._actions
        self.input_current = self.base.cpg._izh.current[:, 0]
        self.t += 1
        self.vxy, _, g, _ = tonic_observation_motion(self.base._robot)
        self.vxy, self.up = self.vxy[:, :2], -g[:, 2]
        if hasattr(self.policy, "reset"):
            self.policy.reset(done)
        return *self._observe(obs), reward, as_torch(done).reshape(-1).bool()
