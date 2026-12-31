"""Headless tonic Go2 task. All Isaac imports are delayed until Kit starts."""
import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

from modules.hg_eval import Criteria, evaluate_episode, touchdowns
from modules.lab_compat import as_torch

from .events import burst_score
from .protocol import controller_options, finish_clock

TASK = "Izh-CPG-Tonic-Flat-Unitree-Go2-v1"
DT, DECIMATION = .005, 4


def _rest_velocity(articulation, n, obs):
    """Verify rest in the solver before using a body-frame velocity at t=0."""
    import torch
    from modules.tonic_locomotion import physx_joint_velocities, physx_view

    data = articulation.data
    observed = [as_torch(getattr(data, name))
                for name in ("root_lin_vel_b", "root_ang_vel_b")]
    if any(v.shape != (n, 3) or not v.is_floating_point() for v in observed):
        raise RuntimeError("Unexpected cached velocity at reset")
    if observed[0].is_cuda:
        torch.cuda.synchronize(observed[0].device)  # Wait for reset writes on Warp streams.
    observed = [v.clone() for v in observed]
    try:
        view = physx_view(articulation)
    except RuntimeError as err:
        raise RuntimeError("INTELS reset requires a live PhysX articulation view") from err
    if not callable(getattr(view, "get_root_velocities", None)):
        raise RuntimeError("INTELS Go2 requires direct PhysX root velocities to verify reset.")
    measured = as_torch(view.get_root_velocities())
    if measured.is_cuda:
        torch.cuda.synchronize(measured.device)
    measured = measured.clone()
    if tuple(measured.shape) != (n, 6) or not measured.is_floating_point():
        raise RuntimeError(f"Unexpected PhysX root velocity shape or dtype: {measured.shape}, {measured.dtype}")
    raw = measured.cpu().numpy()
    cached = np.concatenate([v.cpu().numpy() for v in observed], axis=1)
    if not np.isfinite(raw).all() or not np.isfinite(cached).all():
        raise RuntimeError("Nonfinite velocity after reset")
    # This protocol starts strictly at rest. Only the zero vector is used
    # interchangeably in world and body frames. Never zero a nonzero readback.
    if np.any(raw != 0):
        raise RuntimeError(f"Go2 not at rest after reset. PhysX max |v|={abs(raw[:, :3]).max()} m/s, "
                           f"max |omega|={abs(raw[:, 3:]).max()} rad/s. Retry in a fresh Kit with --limit 1.")
    stale = np.any(cached != raw, axis=1)
    # Validate what actually leaves the wrapper, even during a fixed-action
    # dry run. The old Isaac Lab cache may be stale while both inputs are clean.
    joints = physx_joint_velocities(articulation)
    nominal = as_torch(data.default_joint_vel)
    if joints.shape != (n, 12) or not torch.equal(joints, nominal) or not bool(torch.isfinite(joints).all()):
        raise RuntimeError("Unexpected PhysX joint velocities at the nominal INTELS reset")
    expected_dof = joints - nominal
    for group in ("policy", "critic"):
        if group not in obs or obs[group].shape != (n, 88):
            raise RuntimeError(f"Missing or invalid {group} observation at Go2 reset")
        x = obs[group]
        if not torch.equal(x[:, :3], measured[:, 3:]) or not torch.equal(x[:, 18:30], expected_dof):
            raise RuntimeError(f"Stale velocity in {group} reset observation. Refusing to start rollout.")
    print(f"[INTELS] PhysX reset at rest {n}/{n}, cached velocity differs in {stale.sum()}/{n}", flush=True)
    print(f"[INTELS] Reset policy/critic velocities verified {n}/{n}", flush=True)
    return measured, cached, int(stale.sum()), joints


def rollout(env, policy, job):
    """Observe the first episode only. Timestamp at the beginning of each physics interval."""
    import torch

    engine = job.get("engine", "native")
    if engine not in ("native", "cpp", "cuda"):
        raise ValueError(f"Unknown Isaac engine: {engine}")
    verify = job.get("verify_reset", False) or engine != "native"
    if verify and (policy is not None or job.get("checkpoint")):
        raise ValueError("Verified reset and replay require fixed actions")
    diagnostics = {"engine": engine} if verify else {}
    base = env.unwrapped
    n, device = base.num_envs, base.device
    core = base.cpg._izh
    if n != job["num_envs"] or core.cfg.burst_gap_ms <= 1000 * DT:
        raise ValueError("Invalid batch size or burst sampling rate")
    steps = round(job["seconds"] / (DECIMATION * DT))
    total = DECIMATION * steps
    criteria = Criteria(**job["criteria"])
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    # The original core draws once in its constructor. Rewind before the
    # environment resets it, so that neural-only and Go2 use the first draw.
    core.generator.manual_seed(job["seed"])
    with torch.inference_mode():
        obs, _ = env.reset()
        as_torch(base.episode_length_buf).zero_()
        expected = base._commands.new_tensor([job["speed"], 0., 0.])
        if not torch.allclose(base._commands, expected.expand_as(base._commands)):
            raise ValueError("Unexpected commanded velocity")
        robot = base._robot.data
        rest, observed_b, stale_count, joints = _rest_velocity(base._robot, n, obs)
        rest_w = rest.cpu().numpy().copy()
        start = {k: as_torch(getattr(robot, k)).cpu().numpy().copy() for k in ("root_pos_w", "root_quat_w")}
        start["root_lin_vel_b"], start["root_ang_vel_b"] = rest_w[:, :3], rest_w[:, 3:]
        start["joint_pos"] = as_torch(robot.joint_pos).cpu().numpy().copy()
        start["joint_vel"] = joints.cpu().numpy().copy()
        v0, u0 = (x.cpu().numpy().copy() for x in (core.v, core.u))
        if not all(np.isfinite(x).all() for x in (*start.values(), v0, u0)):
            raise ValueError("Nonfinite initial state")
        audit, targets = {}, None
        if verify:
            from .fast.isaac_replay import verify_reset, joint_targets
            audit = verify_reset(base._robot, rest_w, observed_b, diagnostics)
            initial_targets = joint_targets(base)
            if job["save_traces"]:
                targets = initial_targets.new_empty((total, n, 12))
        # No action intervention on a trained actor. In fixed mode, use a
        # nonzero fore-aft amplitude and zero lateral and reflex corrections.
        fixed = torch.zeros((n, int(base.cfg.action_space)), device=device)
        fixed[:, :4] = job["amplitude"]
        if policy is not None and hasattr(policy, "reset"):
            policy.reset(torch.ones(n, dtype=torch.bool, device=device))
        data = torch.empty((total, n, 16), dtype=torch.float64, device=device)
        command = torch.empty((total, n), dtype=torch.bool, device=device)
        current = torch.empty((total, n, 4), device=device)
        counts = torch.empty((total, n, 2), dtype=torch.long, device=device)
        raw = torch.empty((steps, *fixed.shape), device=device)
        applied = torch.empty_like(raw)
        # Bound the extra kinematic recording even when testing a large batch.
        kin_n = min(n, 4) if job.get("profile") == "smoke" and job["save_traces"] else 0
        motion = {}
        if kin_n:
            for name, width in (("root_pos_w", 3), ("root_quat_w", 4), ("joint_pos", 12),
                                ("joint_target", 12), ("foot_pos_w", 12), ("foot_target_local", 12)):
                motion[name] = torch.empty((total, kin_n, width), device=device, dtype=torch.float32)
        stop = torch.full((n,), total, dtype=torch.long, device=device)
        kind = torch.zeros(n, dtype=torch.int8, device=device)
        original = base._apply_action
        frame = 0

        def sample():
            nonlocal frame
            row = data[frame]
            forces = as_torch(base._contact_sensor.data.net_forces_w)[:, base._feet_ids]
            row[:, :4] = torch.linalg.vector_norm(forces, dim=-1)
            row[:, 4:6] = rest[:, :2] if frame == 0 else as_torch(robot.root_lin_vel_b)[:, :2]
            row[:, 6:10] = base.cpg._theta
            row[:, 10] = base.cpg.valid
            row[:, 11] = core.numerical_failure
            row[:, 12:] = core.last_onset_ms * .001
            current[frame] = core.current
            if frame % DECIMATION == 0:
                applied[frame // DECIMATION] = base._actions
            if kin_n:
                for name in ("root_pos_w", "root_quat_w", "joint_pos"):
                    motion[name][frame] = as_torch(getattr(robot, name))[:kin_n]
                feet = as_torch(robot.body_pos_w)[:kin_n, base._ordered_feet_link_ids]
                motion["foot_pos_w"][frame] = feet.reshape(kin_n, 12)
            original()
            if kin_n:
                motion["joint_target"][frame] = base._processed_actions[:kin_n]
                motion["foot_target_local"][frame] = base._foot_position_targets[:kin_n].reshape(kin_n, 12)
            if targets is not None:
                targets[frame].copy_(joint_targets(base))
            # Capture target validity and any numerical failure before an
            # automatic reset can erase the state of a terminating episode.
            row[:, 11] = torch.maximum(row[:, 11], core.numerical_failure.double())
            command[frame] = base._command_valid
            counts[frame, :, 0] = base.cpg.clock.integration_count
            counts[frame, :, 1] = base.cpg.clock.delivery_count
            frame += 1

        controller = nullcontext()
        if engine != "native":
            from .fast.isaac_replay import replay
            controller = replay(base.cpg, total, engine, DT, diagnostics, plan_dir=job.get("plan_dir"))
        loop_start = time.monotonic()
        with controller:
            base._apply_action = sample
            try:
                for i in range(steps):
                    action = fixed if policy is None else policy(obs)
                    raw[i] = action
                    obs, _, done, _ = env.step(action)
                    if frame != (i + 1) * DECIMATION:
                        raise RuntimeError("Expected 4 physics callbacks per policy interval")
                    first = as_torch(done).reshape(-1).bool() & (kind == 0)
                    fall = as_torch(base.reset_terminated).reshape(-1).bool()
                    stop[first] = frame
                    kind[first & fall], kind[first & ~fall] = 1, 2
                    if policy is not None and hasattr(policy, "reset"):
                        policy.reset(done)
                    if bool((kind != 0).all()):
                        break
            finally:
                base._apply_action = original

        if verify:
            # done.all() above synchronizes each step. This also includes
            # control, recording and stepping overhead, not just PhysX.
            diagnostics["loop_wall_s"] = time.monotonic() - loop_start
        trace = data[:frame].cpu().numpy()
        commands = command[:frame].cpu().numpy()
        currents = current[:frame].cpu().numpy()
        clock_counts = counts[:frame].cpu().numpy()
        stops = stop.cpu().numpy()
        endings = [("completed", "fall", "early_timeout")[k] for k in kind.cpu().tolist()]
        relevant = np.arange(frame)[:, None] < stops[None, :]
        if not np.allclose(currents[relevant], job["current"], atol=1e-5, rtol=1e-6):
            raise RuntimeError("The actual Izh current differs from the protocol")
        if job["save_traces"]:
            if targets is not None:
                audit["joint_targets"] = targets[:frame].cpu().numpy()
            np.savez_compressed(
                Path(job["folder"]) / "trace.npz", time_s=np.arange(frame)*DT, trace=trace,
                end_frames=stops, ending=np.array(endings), first_episode=relevant,
                initial_v=v0, initial_u=u0, **{"initial_" + k: v for k, v in start.items()},
                reset_physx_vel_w=rest_w, reset_observed_vel_b=observed_b,
                **{"motion_" + k: v[:frame].cpu().numpy() for k, v in motion.items()},
                command_valid=commands, current=currents, clock_counts=clock_counts, **audit,
                action_raw=raw[:i+1].cpu().numpy(), action_applied=applied[:i+1].cpu().numpy(),
            )
    episodes = []
    for j, (end, ending) in enumerate(zip(stops, endings)):
        x = trace[:end, j]
        episode = evaluate_episode(x, DT, job["warmup"], job["speed"], "izh", ending, criteria)
        episode["rhythm"] = (burst_score(x[:, 12:], x[:, 11].any(), job["warmup"], end*DT, criteria)
                             if ending == "completed" else dict(episode["cpg"]))
        times = np.arange(end) * DT
        valid = times >= job["warmup"] - 1e-10
        window = x[valid]
        episode.update(
            seconds_observed=float(end * DT),
            steps=int(clock_counts[end-1, j, 0]), deliveries=int(clock_counts[end-1, j, 1]),
            standing_fraction=1.0 - float(commands[:end, j].mean()),
            readout_fraction_all=float(x[:, 10].mean()),
        )
        if len(window) and np.isfinite(window[:, :6]).all():
            episode["mean_vx"] = float(window[:, 4].mean())
            episode["touchdowns"] = [len(touchdowns(times[valid], leg, criteria, DT))
                                     for leg in window[:, :4].T]
        episodes.append(episode)
    return {"episodes": episodes, "diagnostics": {
        **diagnostics, "scope": "go2_tonic", "frames": frame, "sample_period_s": DT,
        "reset_velocity_source": "physx_rest", "reset_stale_envs": stale_count,
        "reset_observations_verified": True,
        "motion_envs": kin_n,
        "current_actual": float(currents[0, 0, 0]),
        "initial_state_sha256": hashlib.sha256(v0.tobytes() + u0.tobytes()).hexdigest(),
        "initial_robot_sha256": hashlib.sha256(b"".join(x.tobytes() for x in start.values())).hexdigest(),
    }}


def configure(cfg, job):
    cfg.sim.dt = cfg.motor_update_period_s = cfg.contact_sensor.update_period = DT
    cfg.decimation = cfg.sim.render_interval = DECIMATION
    cfg.height_scanner.update_period = DT * DECIMATION
    cfg.cpg_fixed_current = job["current"]
    cfg.cpg_izh_config = {"seed": job["seed"]}
    cfg.cpg_topology, cfg.cpg_coupling_strength = job["topology"], job["gain"]
    cfg.neural_h_s, cfg.spike_g_s = (v * .001 for v in job["pair_ms"])
    cfg.scene.num_envs, cfg.seed = job["num_envs"], job["seed"]
    cfg.episode_length_s = job["seconds"] + DT * DECIMATION
    cfg.debug_vis = cfg.eval_mode = cfg.enable_curriculum = False
    cfg.events.push_robot = cfg.events.resample_commands = None
    # Keep the robot pose fixed. Only the neural initial condition varies.
    cfg.events.reset_base = cfg.events.reset_robot_joints = None
    cfg.commands.sample_standing_still_envs = cfg.commands.sample_heading_tracking_envs = False
    cfg.commands.lin_vel_x_ranges = (job["speed"], job["speed"])
    cfg.commands.lin_vel_y_ranges = cfg.commands.ang_vel_z_ranges = (0., 0.)
    cfg.observation_noises.enable = False
    cfg.observation_noise_model = cfg.action_noise_model = None
    if (cfg.cpg_backend != "izh" or not cfg.hold_standing_until_cpg_valid
            or not cfg.enable_reflex_network or cfg.enable_exteroception or cfg.action_space != 20
            or cfg.observation_space != 88):
        raise ValueError("Expected the tonic Izh Go2 task with 20 actions and the standing guard")


def run_isaac(jobs, save):
    """Use one Kit instance. Complete artifacts are saved before Kit's fast exit."""
    from modules.kit_startup import kit_first
    with kit_first(["--viz", "none", "--device", jobs[0]["device"]], force_headless=True):
        _run_kit(jobs, save)


def _run_kit(jobs, save):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli
    from isaaclab_tasks.utils.hydra import hydra_task_config
    from modules.multiclock_cpg import MultiClockCPG
    from modules.multiclock_registration import register_callback
    from scripts.run_go2_hg_sweep import verify_training_clocks, file_hash

    first = jobs[0]
    sys.argv = [sys.argv[0], "--viz", "none", "--device", first["device"]]
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.set_defaults(task=TASK, disable_fabric=False)
    args, remaining = setup_preset_cli(parser)
    sys.argv = [sys.argv[0], *remaining]
    register_callback()

    @hydra_task_config(TASK, "rsl_rl_cfg_entry_point")
    def evaluate(cfg, agent_cfg):
        configure(cfg, first)
        # When resuming inside a refinement the task constructor itself
        # also needs integer-ns bootstrap clocks.
        bootstrap = controller_options(first["pair_ms"])
        cfg.neural_h_s, cfg.spike_g_s = bootstrap["h_s"], bootstrap["g_s"]
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
        if first["checkpoint"]:
            import yaml
            from rsl_rl.runners import OnPolicyRunner
            sidecar = Path(first["checkpoint"]).parent / "params" / "env.yaml"
            if file_hash(sidecar) != first["env_yaml_sha256"]:
                raise ValueError("Training configuration changed")
            training = yaml.load(sidecar.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
            if not math.isclose(float(training.get("cpg_fixed_current") or "nan"), first["current"]):
                raise ValueError("Checkpoint tonic current differs from experiment")
            if training.get("cpg_izh_config") not in (None, "None", "null", {}, {"seed": str(first["seed"])}):
                raise ValueError("Custom trained neuron parameters require a matching experiment")
            verify_training_clocks(cfg, first)
        with launch_simulation(cfg, args):
            raw_env = gym.make(TASK, cfg=cfg)
            try:
                env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
                base = env.unwrapped
                if (not math.isclose(base.physics_dt, DT) or not math.isclose(base.step_dt, DT*DECIMATION)
                        or base._motor_ratio != 1 or len(base._feet_ids) != 4):
                    raise RuntimeError("Unexpected physics clocks or feet")
                policy = None
                if first["checkpoint"]:
                    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=base.device)
                    checkpoint = Path(first["checkpoint"])
                    if file_hash(checkpoint) != first["checkpoint_sha256"]:
                        raise ValueError("Checkpoint changed")
                    runner.load(str(checkpoint))
                    policy = runner.get_inference_policy(device=base.device)
                if first.get("engine", "native") != "native" and first.get("plan_dir") is None:
                    from .fast.precompute_cpg import warmup
                    warmup(first["engine"], base.device)
                for job in jobs:
                    cfg.cpg_topology = job["topology"]
                    cfg.neural_h_s, cfg.spike_g_s = (v * .001 for v in job["pair_ms"])
                    base.cpg = MultiClockCPG(
                        device=base.device, num_envs=base.num_envs, config=cfg.cpg_config,
                        **controller_options(job["pair_ms"]), backend="izh",
                        topology=job["topology"], coupling_strength=job["gain"],
                        izh_config=cfg.cpg_izh_config,
                    )
                    finish_clock(base.cpg, job["pair_ms"])
                    dump_yaml(str(Path(job["folder"]) / "env.yaml"), cfg)
                    print("Isaac", job["topology"], job["pair_ms"], flush=True)
                    start = time.monotonic()
                    result = rollout(env, policy, job)
                    result["diagnostics"]["elapsed_wall_s"] = time.monotonic() - start
                    save(job, result)
            finally:
                raw_env.close()

    evaluate()
