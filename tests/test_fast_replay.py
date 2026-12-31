"""CPU checks for the Isaac adapter. No Kit or hardware is required."""
import copy
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from intels00.isaac import rollout
from modules.multiclock_cpg import MultiClockCPG
from test_intels_isaac import _Wrapper, _job


def _plant(job, *, view="root_view", **kwargs):
    env = _Wrapper(job, **kwargs)
    base = env.unwrapped
    robot = base._robot
    base._processed_actions = torch.zeros(env.num_envs, 12)
    original = base._apply_action

    def publish():
        feet = base.cpg.foot_positions()
        joints = base.cpg.compute_inverse_kinematics(feet)
        targets = joints.permute(0, 2, 1).reshape(env.num_envs, 12)
        published = torch.where(base.cpg.valid[:, None], targets, robot.data.joint_pos)
        original()
        base._processed_actions.copy_(published)
        base._foot_position_targets.copy_(feet)

    base._apply_action = publish
    robot.data.default_root_state = torch.zeros(env.num_envs, 13)
    robot.backend_vel = torch.zeros(env.num_envs, 6)
    robot.reset_reads = 0

    def velocities():
        robot.reset_reads += 1
        return SimpleNamespace(torch=robot.backend_vel)

    del robot.root_view  # Replace the upstream double with a Warp-style proxy.
    if view:
        setattr(robot, view, SimpleNamespace(get_root_velocities=velocities,
                                             get_dof_velocities=lambda: base.solver_dof))
    return env


def _torch_plan(cpg, frames, engine):
    """Test double for the compiled routine. Record native outputs *after* each tick."""
    assert engine == "cpp"
    assert (cpg._izh.current > 0).all() and (cpg._mu > 0).all()
    clone = copy.deepcopy(cpg)
    rows = []
    for _ in range(frames):
        MultiClockCPG.advance(clone, .005)
        fields = {}
        for obj, names in (
            (clone, ("_r", "_r_dot", "_r_ddot", "_theta", "_theta_dot", "phase_valid")),
            (clone._izh, ("last_onset_ms", "period_ms", "numerical_failure")),
            (clone.clock, ("integration_count", "delivery_count")),
        ):
            fields.update({key.lstrip("_"): getattr(obj, key).clone() for key in names})
        rows.append(fields)
    return SimpleNamespace(**{k: torch.stack([x[k] for x in rows]) for k in rows[0]})


@pytest.fixture
def native_plan(monkeypatch):
    monkeypatch.setitem(sys.modules, "intels00.fast.precompute_cpg",
                        SimpleNamespace(precompute=_torch_plan))


@pytest.mark.parametrize("view", ["root_view", "root_physx_view"])
def test_verify_stationary_readback_preserves_stale_cache_in_audit(tmp_path, view):
    job = _job(tmp_path, verify_reset=True, save_traces=True)
    ref = rollout(_plant(job, view=view), None, job)
    env = _plant(job, view=view)
    robot = env.unwrapped._robot
    robot.data.root_lin_vel_b[:, 0] = -.375
    robot.data.root_ang_vel_b[:, 2] = 2.
    result = rollout(env, None, job)
    d = result["diagnostics"]
    assert d["initial_robot_sha256"] == ref["diagnostics"]["initial_robot_sha256"]
    assert d["reset_velocity_source"] == "physx_rest"
    assert d["reset_observations_verified"] is True
    assert d["reset_stale_envs"] == job["num_envs"]
    assert robot.reset_reads == 1
    assert d["cached_root_ang_vel_b_max_abs"] == 2.
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as t:
        assert not t["initial_root_lin_vel_b"].any() and not t["initial_root_ang_vel_b"].any()
        assert not t["physx_initial_root_velocity_w"].any()
        np.testing.assert_array_equal(t["reset_physx_vel_w"], t["physx_initial_root_velocity_w"])
        np.testing.assert_array_equal(t["reset_observed_vel_b"][:, :3], t["cached_initial_root_lin_vel_b"])
        np.testing.assert_array_equal(t["reset_observed_vel_b"][:, 3:], t["cached_initial_root_ang_vel_b"])
        assert (t["cached_initial_root_lin_vel_b"][:, 0] == -.375).all()
        assert (t["cached_initial_root_ang_vel_b"][:, 2] == 2.).all()
        assert not t["trace"][0, :, 4:6].any()
        np.testing.assert_allclose(t["trace"][1, :, 4], .01)


@pytest.mark.parametrize("cause", ["linear", "angular", "nonfinite", "default", "missing"])
def test_no_false_pairing_on_invalid_reset(tmp_path, cause):
    job = _job(tmp_path, engine="cpp", save_traces=True)
    env = _plant(job, view=None if cause == "missing" else "root_view")
    robot = env.unwrapped._robot
    if cause == "default":
        robot.data.default_root_state[0, 7] = .25
    elif cause == "nonfinite":
        robot.backend_vel[2, 0] = torch.nan
    elif cause != "missing":
        robot.backend_vel[1, 0 if cause == "linear" else 4] = 1e-8
    with pytest.raises(RuntimeError, match="reset|stationary"):
        rollout(env, None, job)
    assert not (tmp_path / "trace.npz").exists()
    assert env.unwrapped.callbacks == 0


@pytest.mark.parametrize("group,index", [("policy", 1), ("critic", 23)])
def test_replay_rejects_stale_reset_observations_before_planning(tmp_path, group, index):
    job = _job(tmp_path, engine="cpp", save_traces=True)
    env = _plant(job)
    obs = env.observations()
    obs[group][0, index] = .125
    env.observations = lambda: obs
    with pytest.raises(RuntimeError, match="Stale velocity"):
        rollout(env, None, job)
    assert env.unwrapped.callbacks == 0
    assert not (tmp_path / "trace.npz").exists()


def _compare(tmp_path, endings, seconds=.08):
    def run(engine):
        folder = tmp_path / engine
        folder.mkdir()
        job = _job(folder, engine=engine, verify_reset=True, profile="smoke", save_traces=True, seconds=seconds)
        env = _plant(job, endings=endings)
        base = env.unwrapped
        cpg = base.cpg
        init_advance, init_reset = cpg.advance, cpg.reset
        real_step = base._apply_action
        motor = []

        def observe():
            motor.append(torch.cat([cpg.foot_positions().flatten(1), cpg.get_cpg_states()], 1))
            real_step()

        base._apply_action = observe
        result = rollout(env, None, job)
        assert base._apply_action == observe
        assert base._robot.reset_reads == 1
        assert cpg.advance == init_advance and cpg.reset == init_reset
        with np.load(folder / "trace.npz", allow_pickle=False) as t:
            return result, dict(t), torch.stack(motor).numpy()

    native, ref, expected = run("native")
    fast, trace, motor = run("cpp")
    assert fast["episodes"] == native["episodes"]
    assert 0. <= fast["diagnostics"]["precompute_wall_s"] <= fast["diagnostics"]["loop_wall_s"]
    assert fast["diagnostics"]["initial_state_sha256"] == native["diagnostics"]["initial_state_sha256"]
    mask = ref["first_episode"]
    np.testing.assert_array_equal(trace["first_episode"], mask)
    assert trace["joint_targets"].shape == (*mask.shape, 12)
    if seconds >= .6:
        assert trace["joint_targets"][mask].any()
    for k in ("trace", "clock_counts", "current", "command_valid", "joint_targets"):
        np.testing.assert_array_equal(trace[k][mask], ref[k][mask])
    for k in ("root_pos_w", "root_quat_w", "joint_pos", "joint_target", "foot_pos_w", "foot_target_local"):
        np.testing.assert_array_equal(trace["motion_" + k][mask], ref["motion_" + k][mask])
    np.testing.assert_array_equal(trace["joint_targets"], trace["motion_joint_target"])
    np.testing.assert_array_equal(motor[mask], expected[mask])
    if not mask.all():
        # Terminated rows see their own reset state. Replaying a different
        # first-episode frame on an already-reset robot would leak old commands.
        assert not trace["clock_counts"][~mask].any()
        assert not trace["command_valid"][~mask].any()


@pytest.mark.parametrize("endings", [
    {},
    {1: {0: "fall"}, 2: {1: "timeout"}, 3: {0: "timeout"}},
    {1: {0: "fall"}, 2: {1: "timeout", 2: "fall"}},
])
def test_mock_replay_matches_every_first_episode_frame(tmp_path, native_plan, endings):
    _compare(tmp_path, endings)


def test_restore_hooks_on_error(tmp_path, native_plan):
    job = _job(tmp_path, engine="cpp", save_traces=True)
    env = _plant(job, skip_callback=True)
    base = env.unwrapped
    before = base._apply_action, base.cpg.reset, base.cpg.advance
    with pytest.raises(RuntimeError, match="physics callbacks"):
        rollout(env, None, job)
    assert before == (base._apply_action, base.cpg.reset, base.cpg.advance)
    assert not (tmp_path / "trace.npz").exists()


def test_reject_policy_or_changed_amplitude(tmp_path, native_plan):
    job = _job(tmp_path, engine="cpp", save_traces=True)
    env = _plant(job)
    with pytest.raises(ValueError, match="fixed actions"):
        rollout(env, lambda _: torch.zeros(3, 20), job)
    old = env.step

    def change_action(x):
        if env.actions:
            x = x.clone()
            x[1, 2] = .1
        return old(x)

    env.step = change_action
    with pytest.raises(RuntimeError, match="constant current"):
        rollout(env, None, job)
    assert not (tmp_path / "trace.npz").exists()


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")
def test_compiled_replay_through_burst_and_partial_resets(tmp_path):
    # This run extends beyond the initial standing hold and exercises the
    # actual compiled engine, not the native_plan test double.
    _compare(tmp_path, {1: {0: "fall"}, 3: {2: "timeout"}}, seconds=.6)


def test_cached_replay_loads_exactly_once_and_no_traces(tmp_path, monkeypatch):
    job = _job(tmp_path, engine="cpp", plan_dir=str(tmp_path), save_traces=False)
    calls = []

    def load(cpg, frames, engine, directory):
        calls.append((frames, engine, directory))
        return _torch_plan(cpg, frames, engine)

    monkeypatch.setitem(sys.modules, "intels00.fast.plan_store", SimpleNamespace(load_plan=load))
    monkeypatch.setitem(sys.modules, "intels00.fast.precompute_cpg", None)
    result = rollout(_plant(job), None, job)
    assert calls == [(16, "cpp", str(tmp_path))]
    assert "precompute_wall_s" not in result["diagnostics"]
    assert result["diagnostics"]["plan_load_wall_s"] >= 0
    assert not (tmp_path / "trace.npz").exists()


@pytest.mark.parametrize("save", [False, True])
def test_bad_joint_layout_does_not_change_legacy_mode(tmp_path, native_plan, save):
    job = _job(tmp_path, engine="cpp", save_traces=save)
    env = _plant(job)
    env.unwrapped._processed_actions = torch.zeros(3, 8)
    with pytest.raises(RuntimeError, match="12 floating-point"):
        rollout(env, None, job)
    assert env.unwrapped.callbacks == 0
    # The upstream recorder still checks PhysX but needs no extra audit fields.
    legacy = _job(tmp_path, save_traces=save)
    result = rollout(_Wrapper(legacy), None, legacy)
    assert "engine" not in result["diagnostics"]
    if save:
        with np.load(tmp_path / "trace.npz", allow_pickle=False) as t:
            assert "joint_targets" not in t and "physx_initial_root_velocity_w" not in t


def _fixed_plant(job):
    env = _plant(job)
    # Actual Go2 geometry and fixed radius, including the corrected +Y axis.
    base = env.unwrapped
    cfg = copy.copy(base.cpg.cfg)
    cfg.hip_length, cfg.hip_y_left_sign = .0955, 1
    cfg.use_fixed_initialization = True
    cfg.fixed_robot_height, cfg.fixed_ground_clearance, cfg.fixed_ground_penetration = .30, .05, .005
    base.cpg = MultiClockCPG(
        device="cpu", num_envs=base.num_envs, config=cfg, backend="izh",
        topology=job["topology"], coupling_strength=job["gain"], izh_config={"seed": job["seed"]},
        h_s=job["pair_ms"][0] * .001, g_s=job["pair_ms"][1] * .001,
    )
    return env


@pytest.fixture
def offline_run(tmp_path):
    if not shutil.which("g++"):
        pytest.skip("C++ compiler unavailable")
    from intels00.fast.offline import run_fast

    offline, isaac = tmp_path / "offline", tmp_path / "isaac"
    offline.mkdir()
    isaac.mkdir()
    job = _job(offline, engine="cpp", profile="smoke", seconds=.6, plan_dir=str(tmp_path / "plans"), save_traces=True)
    reference = run_fast(job)
    return {**job, "folder": isaac}, reference


def test_real_offline_plan_matches_in_memory_and_native_controller(tmp_path, offline_run):
    job, reference = offline_run
    cached = rollout(_fixed_plant(job), None, job)
    assert cached["diagnostics"]["initial_state_sha256"] == reference["diagnostics"]["initial_state_sha256"]
    assert cached["diagnostics"]["plan_load_wall_s"] >= 0
    with np.load(job["folder"] / "trace.npz", allow_pickle=False) as t:
        replay = dict(t)
    # Plans store rhythm and amplitude, never old Cartesian targets.
    expected_y = np.array([.0955, -.0955, .0955, -.0955], dtype=np.float32)
    y = replay["motion_foot_target_local"][..., 1::3]
    np.testing.assert_allclose(y, np.broadcast_to(expected_y, y.shape), rtol=0, atol=1e-7)
    with np.load(tmp_path / "offline/trace.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["theta"], replay["trace"][:, :, 6:10])
        np.testing.assert_array_equal(a["valid"], replay["trace"][:, :, 10])
        np.testing.assert_array_equal(a["last_onset_ms"] * .001, replay["trace"][:, :, 12:])
    # Two independent paths: real compiled calculation without a plan file,
    # and old PyTorch integration inside every simulated physics callback.
    for engine in ("cpp", "native"):
        folder = tmp_path / engine
        folder.mkdir()
        direct = {**job, "folder": folder, "engine": engine, "plan_dir": None, "verify_reset": True}
        result = rollout(_fixed_plant(direct), None, direct)
        assert result["episodes"] == cached["episodes"]
        assert "plan_load_wall_s" not in result["diagnostics"]
        with np.load(folder / "trace.npz", allow_pickle=False) as t:
            assert set(t.files) == set(replay)
            for k, expected in replay.items():
                np.testing.assert_array_equal(t[k], expected, strict=True, err_msg=k)


def test_real_offline_plan_rejects_mismatched_inputs(offline_run):
    job, _ = offline_run
    for changes in (dict(amplitude=.25), dict(pair_ms=[.8, .8]), dict(topology="star"),
                    dict(seed=31), dict(num_envs=4), dict(gain=.2), dict(seconds=.4)):
        changed = {**job, **changes}
        with pytest.raises(ValueError, match="matching plan"):
            rollout(_fixed_plant(changed), None, changed)
    assert not (job["folder"] / "trace.npz").exists()


def test_corrupt_or_swapped_plan_rejected_before_rollout_is_saved(tmp_path, offline_run):
    from intels00.fast.offline import run_fast

    job, reference = offline_run
    path = tmp_path / "plans" / reference["diagnostics"]["plan_file"]
    assert path.is_file()
    with path.open("ab") as f:
        f.write(b"damaged")
    with pytest.raises(ValueError, match="Corrupt plan"):
        rollout(_fixed_plant(job), None, job)
    # Even a complete different plan with its own good checksum must fail.
    other = run_fast({**job, "seed": 31, "save_traces": False})
    second = path.parent / other["diagnostics"]["plan_file"]
    shutil.copyfile(second, path)
    shutil.copyfile(second.with_suffix(".sha256"), path.with_suffix(".sha256"))
    with pytest.raises(ValueError, match="Mismatched plan"):
        rollout(_fixed_plant(job), None, job)
    assert not (job["folder"] / "trace.npz").exists()
