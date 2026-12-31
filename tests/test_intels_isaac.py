"""CPU checks for the Go2 recorder. The plant is synthetic; the Izh clock is real."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from intels00.isaac import rollout
from intels00.neural import run_neural
from modules.hg_eval import Criteria
from modules.izh_neurons import IzhConfig
from modules.multiclock_cpg import MultiClockCPG


def _job(folder, **kw):
    settings = dict(
        pair_ms=[0.4, 0.8], topology="full", gain=0.1, current=5.0,
        device="cpu", num_envs=3, seed=7, seconds=0.08, warmup=0.0,
        criteria=asdict(Criteria()), folder=folder, save_traces=False,
        speed=0.4, amplitude=0.45, task="Izh-CPG-Tonic-Flat-Unitree-Go2-v1",
    )
    return {**settings, **kw}


class _Plant:
    """Expose the subset of the DirectRLEnv used by the rollout recorder."""

    def __init__(self, job):
        n = self.num_envs = job["num_envs"]
        self.device = "cpu"
        self.cfg = SimpleNamespace(action_space=20, observation_space=88,
                                   decimation=4, action_scale=0.5,
                                   hold_standing_until_cpg_valid=True,
                                   cpg_fixed_current=job["current"])
        self.step_dt, self.physics_dt = 0.02, 0.005
        self._feet_ids = [2, 4, 1, 3]  # nontrivial order, body 0 is not a foot
        self._contact_sensor = SimpleNamespace(data=SimpleNamespace(
            net_forces_w=torch.zeros(n, 5, 3)))
        self._robot = SimpleNamespace(data=SimpleNamespace(
            root_lin_vel_b=torch.zeros(n, 3), root_pos_w=torch.zeros(n, 3),
            root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
            root_ang_vel_b=torch.zeros(n, 3), joint_pos=torch.zeros(n, 12),
            joint_vel=torch.zeros(n, 12), default_joint_vel=torch.zeros(n, 12)))
        self.solver_vel = torch.zeros(n, 6)
        self.solver_dof = torch.zeros(n, 12)
        self._robot.root_view = SimpleNamespace(get_root_velocities=lambda: self.solver_vel,
                                                get_dof_velocities=lambda: self.solver_dof)
        self._robot.data.body_pos_w = torch.arange(n*15.).reshape(n, 5, 3)
        self._ordered_feet_link_ids = [2, 4, 1, 3]
        self._processed_actions = torch.zeros(n, 12)
        self._foot_position_targets = torch.zeros(n, 4, 3)
        self._actions = torch.zeros(n, 20)
        self._commands = torch.zeros(n, 3)
        self._commands[:, 0] = job["speed"]
        self._command_valid = torch.zeros(n, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.reset_terminated = torch.zeros(n, dtype=torch.bool)
        self.cpg = MultiClockCPG(
            device="cpu", num_envs=n, backend="izh", topology=job["topology"],
            h_s=job["pair_ms"][0] * 0.001, g_s=job["pair_ms"][1] * 0.001,
            coupling_strength=job["gain"], izh_config=IzhConfig(seed=job["seed"]),
        )
        self.callbacks = 0

    def _apply_action(self):
        self.callbacks += 1
        self._processed_actions.fill_(self.callbacks)
        self._foot_position_targets.fill_(self.callbacks / 100)
        self._command_valid.copy_(self.cpg.valid)
        self.cpg.advance(self.physics_dt)
        self._contact_sensor.data.net_forces_w[:, self._feet_ids, 2] = (
            torch.arange(4.) + self.callbacks * 10)
        self._robot.data.root_lin_vel_b[:, 0] = self.callbacks * .01


class _Wrapper:
    """Like the RSL wrapper, return post-reset observations and per-env done."""

    def __init__(self, job, *, skip_callback=False, endings=None):
        self.unwrapped = _Plant(job)
        self.skip_callback, self.endings = skip_callback, endings or {}
        self.actions = []
        self.num_envs = job["num_envs"]
        self.device = "cpu"

    def observations(self):
        obs = torch.zeros(self.num_envs, 88)
        obs[:, 37:57] = self.unwrapped._actions
        return {"policy": obs, "critic": obs.clone()}

    def reset(self):
        base = self.unwrapped
        base.cpg.reset(torch.arange(self.num_envs))
        base.episode_length_buf.fill_(17)
        return self.observations(), {}

    def step(self, action):
        base = self.unwrapped
        if not self.actions:
            assert not base.episode_length_buf.any()
        assert tuple(action.shape) == (self.num_envs, 20)
        self.actions.append(action.clone())
        base._actions.copy_(action)
        # Tonic task: 8 amplitude components + 12 reflex components. Excitation
        # I=5 corresponds to the midpoint (zero) in the four internal drive slots.
        drive = torch.zeros(self.num_envs, 4)
        base.cpg.latch_actions(torch.cat((action[:, :8], drive), dim=1) * .5)
        for _ in range(base.cfg.decimation - int(self.skip_callback)):
            base._apply_action()
        base.episode_length_buf += 1
        base.reset_terminated.zero_()
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        for idx, cause in self.endings.get(len(self.actions), {}).items():
            done[idx] = True
            base.reset_terminated[idx] = cause == "fall"
        if done.any():
            base.cpg.reset(torch.where(done)[0])
            base._actions[done] = 0
            base.episode_length_buf[done] = 0
        return self.observations(), torch.zeros(self.num_envs), done, {}


def test_first_done_is_final_even_when_wrapper_autoresets(tmp_path):
    job = _job(tmp_path, save_traces=True)
    env = _Wrapper(job, endings={1: {0: "fall"}, 2: {1: "timeout"},
                                  3: {0: "timeout", 1: "fall"}})
    original = env.unwrapped._apply_action
    result = rollout(env, None, job)
    episodes = result["episodes"]
    assert [ep["ending"] for ep in episodes] == ["fall", "early_timeout", "completed"]
    assert episodes[0]["gait"]["ok"] is False
    assert episodes[1]["gait"]["ok"] is None
    assert episodes[2]["gait"]["ok"] is False  # no complete touchdown cycles
    assert env.unwrapped.callbacks == 16
    assert env.unwrapped._apply_action == original
    assert len(env.actions) == 4
    for action in env.actions:
        torch.testing.assert_close(action[:, :4], torch.full((3, 4), job["amplitude"]))
        assert not action[:, 4:].any()
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as t:
        np.testing.assert_array_equal(t["end_frames"], [4, 8, 16])
        np.testing.assert_array_equal(t["first_episode"],
                                      np.arange(16)[:, None] < [4, 8, 16])
        np.testing.assert_allclose(t["time_s"], np.arange(16) * 0.005)
        # Sample at the start of the physics tick, in FL, FR, RL, RR order.
        np.testing.assert_array_equal(t["trace"][0, 0, :4], np.zeros(4))
        np.testing.assert_array_equal(t["trace"][1, 0, :4], [10, 11, 12, 13])
        np.testing.assert_allclose(t["trace"][:, 2, 4], np.arange(16) * 0.01)
        np.testing.assert_array_equal(t["action_raw"], torch.stack(env.actions).numpy())
        np.testing.assert_array_equal(t["action_applied"], t["action_raw"])
        np.testing.assert_array_equal(t["clock_counts"][[3, 7, 15], [0, 1, 2], 1],
                                      [25, 50, 100])
    assert [ep["deliveries"] for ep in episodes] == [25, 50, 100]
    json.dumps(result, allow_nan=False)


def test_same_seed_pairs_the_start_across_clocks(tmp_path):
    def initial(**kw):
        job = _job(tmp_path, seconds=.04, **kw)
        return rollout(_Wrapper(job), None, job)["diagnostics"]["initial_state_sha256"]

    first = initial()
    assert len(first) == 64
    assert first == run_neural(_job(tmp_path, seconds=.04))["diagnostics"]["initial_state_sha256"]
    assert initial(pair_ms=[0.2, 0.4]) == first
    assert initial(seed=19) != first


def test_all_finished_truncates_allocations_at_last_callback(tmp_path):
    job = _job(tmp_path, save_traces=True)
    env = _Wrapper(job, endings={1: {0: "fall"}, 2: {1: "fall", 2: "fall"}})
    result = rollout(env, None, job)
    assert result["diagnostics"]["frames"] == env.unwrapped.callbacks == 8
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as t:
        np.testing.assert_array_equal(t["end_frames"], [4, 8, 8])
        assert t["trace"].shape == (8, 3, 16)
        assert t["action_raw"].shape == t["action_applied"].shape == (2, 3, 20)
        assert t["first_episode"].shape == (8, 3)


def test_wrong_tonic_current_is_not_reported_as_a_robot_failure(tmp_path):
    # Fake plant always applies 5.0. Simulate a mismatch with the requested drive.
    job = _job(tmp_path, current=4.5, save_traces=True)
    with pytest.raises(RuntimeError, match="current"):
        rollout(_Wrapper(job), None, job)
    assert not (tmp_path / "trace.npz").exists()


def test_reject_missing_physics_callback_and_restore_hook(tmp_path):
    job = _job(tmp_path)
    env = _Wrapper(job, skip_callback=True)
    original = env.unwrapped._apply_action
    with pytest.raises(RuntimeError, match="4 physics callbacks"):
        rollout(env, None, job)
    assert env.unwrapped._apply_action == original


def test_tonic_policy_reflex_slots_and_action_feedback_are_untouched(tmp_path):
    job = _job(tmp_path)
    env = _Wrapper(job)
    # Distinct values including 8:12 detect unintended free-drive substitution.
    actions = torch.arange(60, dtype=torch.float32).reshape(3, 20) / 100
    observations = []

    def policy(obs):
        observations.append(obs["policy"].clone())
        return actions.clone()

    rollout(env, policy, job)
    assert len(observations) == 4
    assert not observations[0][:, 37:57].any()
    for obs in observations[1:]:
        torch.testing.assert_close(obs[:, 37:57], actions)
    for received in env.actions:
        torch.testing.assert_close(received, actions)


def test_stale_first_frame_uses_only_verified_physx_rest_and_keeps_raw_values(tmp_path):
    job = _job(tmp_path, profile="smoke", num_envs=5, save_traces=True)
    clean = rollout(_Wrapper(job), None, job)
    env = _Wrapper(job)
    plant = env.unwrapped
    plant._robot.data.root_lin_vel_b[1, 0] = -.27
    plant._robot.data.root_ang_vel_b[4, 2] = 1.14
    result = rollout(env, None, job)
    diag = result["diagnostics"]
    assert diag["reset_stale_envs"] == 2 and diag["motion_envs"] == 4
    assert diag["initial_robot_sha256"] == clean["diagnostics"]["initial_robot_sha256"]
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as t:
        assert not t["reset_physx_vel_w"].any()
        assert t["reset_observed_vel_b"][1, 0] == pytest.approx(-.27)
        assert t["reset_observed_vel_b"][4, 5] == pytest.approx(1.14)
        assert not t["initial_root_lin_vel_b"].any() and not t["initial_root_ang_vel_b"].any()
        assert not t["trace"][0, :, 4:6].any()
        np.testing.assert_allclose(t["trace"][1, :, 4], .01)
        assert t["motion_joint_pos"].shape == (16, 4, 12)
        np.testing.assert_allclose(t["motion_joint_target"][:, 2, 1], np.arange(1, 17))
        np.testing.assert_allclose(t["motion_foot_pos_w"][0, 0, :3], [6, 7, 8])
        np.testing.assert_allclose(t["motion_foot_target_local"][0], .01)


@pytest.mark.parametrize("component", [0, 2, 3, 5])
def test_real_motion_at_reset_aborts_before_action(tmp_path, component):
    job = _job(tmp_path, save_traces=True)
    env = _Wrapper(job)
    env.unwrapped.solver_vel[0, component] = 1e-10
    with pytest.raises(RuntimeError, match="not at rest"):
        rollout(env, None, job)
    assert not env.actions and not (tmp_path / "trace.npz").exists()


@pytest.mark.parametrize("group", ["policy", "critic"])
@pytest.mark.parametrize("component", [0, 2, 18, 29])
def test_stale_observation_never_reaches_actor(tmp_path, group, component):
    job = _job(tmp_path)
    env = _Wrapper(job)
    obs = env.observations()
    obs[group][0, component] = .25
    env.observations = lambda: obs
    with pytest.raises(RuntimeError, match="Stale velocity"):
        rollout(env, lambda obs: pytest.fail("actor should not run"), job)
    assert not env.actions


def test_valid_policy_runs_despite_stale_derived_cache(tmp_path):
    job = _job(tmp_path)
    env = _Wrapper(job)
    env.unwrapped._robot.data.root_ang_vel_b[0, 2] = .25
    env.unwrapped._robot.data.joint_vel[0, 1] = -1.
    result = rollout(env, lambda obs: torch.zeros(3, 20), job)
    assert result["diagnostics"]["reset_stale_envs"] == 1
    assert result["diagnostics"]["reset_observations_verified"]
    assert len(env.actions) == 4


def test_bad_joint_reset_is_detected_before_first_action(tmp_path):
    env = _Wrapper(_job(tmp_path))
    env.unwrapped.solver_dof[2, 11] = .01
    with pytest.raises(RuntimeError, match="PhysX joint velocities"):
        rollout(env, None, _job(tmp_path))
    assert not env.actions
