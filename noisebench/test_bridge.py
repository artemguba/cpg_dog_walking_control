"""CPU contracts for the sensor/action boundary. No simulated gait claims.

The fake articulation deliberately uses two independent permutations, stale
cached velocities and immediate auto-resets. Actual Torch policies, CPG,
sensor streams, PhysX reader code and PPO are used.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from noisebench import bridge
from noisebench.actors import Actor
from noisebench.ppo import train
from noisebench.sensors import Case, WARMUP


ART_TO_LEG = torch.tensor([7, 5, 1, 0, 3, 10, 4, 8, 11, 6, 9, 2])
ART_TO_BACKEND = torch.tensor([2, 8, 10, 1, 3, 9, 5, 6, 0, 7, 11, 4])


class Plant:
    num_envs, device = 2, "cpu"

    def __init__(self):
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)
        self._commands = torch.tensor([[.4, 0., 0.]]).repeat(2, 1)
        self.actions = []
        self.root_velocity = torch.zeros(2, 6)
        self.backend_dq = torch.zeros(2, 12)
        self.terminate = self.truncate = (False, False)
        rest = torch.arange(12, dtype=torch.float32).repeat(2, 1) / 4
        data = SimpleNamespace(
            root_pos_w=torch.tensor([[0., 0., .3], [3., 4., .3]]),
            root_quat_w=torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1),
            GRAVITY_VEC_W=torch.tensor([[0., 0., -1.]]).repeat(2, 1),
            joint_pos=rest.clone(), default_joint_pos=rest,
            default_joint_vel=torch.zeros_like(rest),
            joint_ordering=SimpleNamespace(user_to_backend=ART_TO_BACKEND),
            # Stale on purpose. The reader must take velocities from the view.
            joint_vel=torch.full_like(rest, 999.),
            root_lin_vel_b=torch.full((2, 3), 999.), root_ang_vel_b=torch.full((2, 3), 999.),
        )
        self._robot = SimpleNamespace(
            joint_names=[bridge.JOINTS[i] for i in ART_TO_LEG.tolist()],
            data=data,
            root_view=SimpleNamespace(
                get_root_transforms=lambda: torch.cat((data.root_pos_w, data.root_quat_w), 1),
                get_root_velocities=lambda: self.root_velocity,
                get_dof_velocities=lambda: self.backend_dq,
            ),
            write_root_velocity_to_sim=self._write_velocity,
        )

    def _write_velocity(self, velocity, env_ids):
        self.root_velocity[env_ids] = velocity

    def reset(self):
        self.root_velocity.zero_()
        self.backend_dq.zero_()
        data = self._robot.data
        data.joint_pos.copy_(data.default_joint_pos)
        self.episode_length_buf.fill_(99)
        self.actions.clear()

    def step(self, action):
        self.actions.append(action.clone())
        self.episode_length_buf += 1
        data = self._robot.data
        data.joint_pos.copy_(data.default_joint_pos + action * .5)
        terminated, truncated = torch.tensor(self.terminate), torch.tensor(self.truncate)
        stop = terminated | truncated
        data.joint_pos[stop] = data.default_joint_pos[stop]
        self.episode_length_buf[stop] = 0
        return {}, -action.square().mean(1), terminated, truncated, {}


def direct(kind="gru", case=Case("clean"), training=False, feedback=0.):
    env = bridge.Matched(Plant(), kind, 11, False, feedback)
    return env.scenario(case, torch.tensor([1, 3]), training=training)


class TonicWrapper:
    def __init__(self):
        b = self.unwrapped = Plant()
        b.cpg = SimpleNamespace(_theta=torch.zeros(2, 4), valid=torch.ones(2, dtype=torch.bool),
                                _izh=SimpleNamespace(v=torch.zeros(2, 8), u=torch.zeros(2, 8),
                                                     current=torch.full((2, 4), 5.),
                                                     generator=torch.Generator()))
        b._command_valid = torch.ones(2, dtype=torch.bool)
        b._apply_action = self._apply_action
        self.frames = 4

    def _apply_action(self):
        self.unwrapped._command_valid[0] = self.index != 1
        self.index += 1

    def reset(self):
        self.unwrapped.reset()
        x = torch.zeros(2, 88)
        x[:, 5] = -1.
        return {"policy": x, "critic": x.clone()}, {}

    def step(self, action):
        self.index = 0
        self.unwrapped._actions = action.clone()
        for _ in range(self.frames):
            self.unwrapped._apply_action()
        x = torch.ones(2, 88)
        return {"policy": x, "critic": x.clone()}, torch.ones(2), torch.tensor([0, 1]), {}


class BridgeTests(unittest.TestCase):
    def test_articulation_and_physx_order_and_velocity_source(self):
        base = Plant()
        base.reset()
        data = base._robot.data
        q = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        data.joint_pos += q[:, ART_TO_LEG]
        base.backend_dq[:, ART_TO_BACKEND] = 2. * q[:, ART_TO_LEG]
        base.root_velocity[0, :3] = torch.tensor([1., 2., 3.])
        base.root_velocity[1, 3:] = torch.tensor([4., 5., 6.])
        data.root_quat_w[1] = torch.tensor([0., 0., 1., 0.])  # yaw pi
        order = bridge.joint_order(base._robot.joint_names, "cpu")
        packet, vxy, up = bridge.read_robot(base, order)
        torch.testing.assert_close(packet[:, 6:18], q)
        torch.testing.assert_close(packet[:, 18:], 2. * q)
        torch.testing.assert_close(vxy, torch.tensor([[1., 2.], [0., 0.]]))
        torch.testing.assert_close(packet[1, :3], torch.tensor([-4., -5., 6.]))
        torch.testing.assert_close(up, torch.ones(2))
        with self.assertRaises(ValueError):
            bridge.joint_order(list(bridge.JOINTS[:-1]) + [bridge.JOINTS[0]], "cpu")

    def test_neutral_warmup_and_first_unmasked_action(self):
        env = direct()
        obs, features = env.reset()
        self.assertEqual(obs.shape, (2, 45))
        self.assertFalse(features.any())
        self.assertFalse(env.base.episode_length_buf.any())
        raw = torch.arange(24, dtype=torch.float32).reshape(2, 12) / 15
        for _ in range(WARMUP):
            env.step(raw)
            self.assertFalse(env.base.actions[-1].any())
            self.assertFalse(env.guard.any())
        obs, _, _, done = env.step(raw)
        self.assertFalse(done.any())
        torch.testing.assert_close(env.base.actions[-1], raw.tanh()[:, ART_TO_LEG])
        torch.testing.assert_close(obs[:, 9:21], .5 * raw.tanh())
        torch.testing.assert_close(obs[:, 33:], raw.tanh())
        initial = env.initial_robot
        env.reset()
        self.assertEqual(env.initial_robot, initial)
        self.assertFalse(env.previous.any())
        with self.assertRaises(ValueError):
            env.step(raw * float("nan"))

    @patch.object(bridge, "WARMUP", 0)
    def test_training_partial_reset_and_post_sample_kick(self):
        env = direct(case=Case("kick_hold4", hold=4, kick=True), training=True)
        env.reset()
        obs, _, _, _ = env.step(torch.ones(2, 12))
        self.assertFalse(env.vxy.any())
        self.assertFalse(obs[0, 9:21].any())  # lost tick 1
        self.assertTrue(obs[1, 9:21].any())
        self.assertTrue(obs[:, 33:].all())  # command history survives loss
        env.base.truncate = (False, True)
        obs, _, _, done = env.step(torch.ones(2, 12))
        self.assertEqual(done.tolist(), [False, True])
        self.assertEqual(env.ages.tolist(), [2, 0])
        self.assertEqual(env.stream.k.tolist(), [3, 1])
        self.assertEqual(env.stream.age.tolist(), [2, 0])
        self.assertFalse(obs[1, 33:].any())
        torch.testing.assert_close(env.vxy[:, 1], torch.tensor([.2, 0.]))
        env.base.terminate, env.base.truncate = (True, False), (False, False)
        _, _, _, done = env.step(torch.zeros(2, 12))
        self.assertEqual(done.tolist(), [True, False])

    @patch.object(bridge, "WARMUP", 0)
    def test_feedback_reads_received_packet_before_advancing_real_izh(self):
        env = direct("izh", Case("encoder"), feedback=.2)
        env.reset()
        raw = torch.ones(2, 12)
        env.step(raw)
        torch.testing.assert_close(env.input_current, torch.full((2,), 5.))
        self.assertTrue(env.guard.all())  # Izh readout cannot exist at startup
        self.assertFalse(env.applied.any())
        self.assertFalse(env.packet[:, 6].any())
        torch.testing.assert_close(env.received[:, 6], torch.tensor([.08, 0.]))
        env.step(raw)
        expected = 5. + .2 * torch.tanh(torch.tensor([.08 / .25, 0.]))
        torch.testing.assert_close(env.input_current, expected)
        self.assertEqual(env.rhythm.cpg.clock.integration_count.tolist(), [800, 800])
        self.assertEqual(env.rhythm.cpg.clock.delivery_count.tolist(), [400, 400])

    @patch.object(bridge, "WARMUP", 0)
    def test_tonic_guard_reads_each_substep_and_restores_callback(self):
        wrapped = TonicWrapper()
        original = wrapped.unwrapped._apply_action
        resets = []
        env = bridge.Tonic(wrapped, SimpleNamespace(reset=resets.append), seed=8)
        env.scenario(Case("hold1", hold=1), torch.tensor([1, 1]))
        env.reset()
        obs, _, _, done = env.step(torch.zeros(2, 20))
        self.assertEqual(done.tolist(), [False, True])
        self.assertEqual(env.guard.tolist(), [True, False])  # failure only on frame 2 of 4
        self.assertTrue(wrapped.unwrapped._command_valid.all())
        self.assertEqual([x.bool().tolist() for x in resets], [[True, True], [False, True]])
        self.assertFalse(obs["policy"][:, :3].any())
        self.assertTrue(obs["policy"][:, 30:].all())
        self.assertTrue(obs["critic"].all())
        self.assertIs(wrapped.unwrapped._apply_action, original)
        wrapped.frames = 3
        with self.assertRaises(RuntimeError):
            env.step(torch.zeros(2, 20))
        self.assertIs(wrapped.unwrapped._apply_action, original)

    def test_height_above_local_terrain(self):
        base = Plant()
        base._noise_ground = SimpleNamespace(data=SimpleNamespace(ray_hits_w=torch.tensor(
            [[[1., 2., .9], [0., .1, .05]], [[3., 4., .1], [-1., 3., .2]]])))
        p = bridge.position(base)
        torch.testing.assert_close(p[:, 2], torch.tensor([.25, .20]))
        torch.testing.assert_close(base._robot.data.root_pos_w[:, 2], torch.full((2,), .3))
        hits = base._noise_ground.data.ray_hits_w
        hits[0, 0].fill_(torch.nan)
        hits[1, 0, 0] += .2
        z = bridge.position(base)[:, 2]
        self.assertAlmostEqual(float(z[0]), .25)
        self.assertTrue(torch.isnan(z[1]))

    def test_reset_requires_true_3d_rest_upright_and_correct_command(self):
        env = direct()
        env.reset()
        env.base.root_velocity[0, 2] = .01
        with self.assertRaises(RuntimeError):
            bridge.check_reset(env.base, env.packet, env.vxy)
        env.base.root_velocity.zero_()
        env.packet[0, 4] = -.05
        with self.assertRaises(RuntimeError):
            bridge.check_reset(env.base, env.packet, env.vxy)
        env.base._commands[0, 0] = 0.
        with self.assertRaises(RuntimeError):
            env.reset()

    def test_short_ppo_across_warmup(self):
        torch.manual_seed(100)
        model = Actor("gru", hidden=16)
        env = direct(training=True)
        initial = model.head.weight.detach().clone()
        with tempfile.TemporaryDirectory() as folder:
            row = train(model, env, updates=2, seed=3, output=folder, horizon=32, epochs=1)
            self.assertEqual(row["transitions"], 128)
            self.assertTrue((Path(folder) / "policy.pt").is_file())
        self.assertFalse(torch.stack(env.base.actions[:WARMUP]).any())
        self.assertTrue(torch.stack(env.base.actions[WARMUP:]).any())
        self.assertFalse(torch.equal(initial, model.head.weight))
