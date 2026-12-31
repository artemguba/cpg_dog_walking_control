"""Record one real Go2 rollout, its CPG spike bins, and foot contacts."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "exts/cpg")]


def configure_controller(cfg, snapshot):
    for key in ("cpg_backend", "neural_h_s", "spike_g_s", "cpg_topology", "cpg_coupling_strength",
                "enable_reflex_network", "enable_exteroception", "observe_cpg_design_parameters",
                "action_scale", "reflex_h_s", "motor_update_period_s", "decimation"):
        setattr(cfg, key, snapshot[key])
    cfg.sim.dt = snapshot["physics_s"]
    cfg.sim.render_interval = cfg.decimation
    cfg.contact_sensor.update_period = snapshot["contact_sensor_s"]
    cfg.height_scanner.update_period = snapshot["height_scanner_s"]
    cfg.cpg_fixed_current = snapshot.get("cpg_fixed_current")
    if "hold_standing_until_cpg_valid" in snapshot:
        cfg.hold_standing_until_cpg_valid = snapshot["hold_standing_until_cpg_valid"]
    cfg.cpg_config = deepcopy(cfg.cpg_config)
    # A legacy manifest predates the physical Go2 hip convention.
    if snapshot["cpg_design"].get("hip_y_left_sign", -1) != cfg.cpg_config.hip_y_left_sign:
        raise ValueError("Incompatible hip_y_left_sign in training manifest. Use its original code revision.")
    for key, value in snapshot["cpg_design"].items():
        setattr(cfg.cpg_config, key, tuple(value) if isinstance(value, list) else value)
    if snapshot["izh_config"] is not None:
        from modules.izh_neurons import IzhConfig
        cfg.cpg_izh_config = IzhConfig(**snapshot["izh_config"])


def manifest_task(manifest):
    if manifest.get("task"):
        return manifest["task"]
    if manifest["controller"].get("cpg_fixed_current") is not None:
        return "Izh-CPG-Tonic-Flat-Unitree-Go2-v1"
    return "Izh-CPG-Flat-Unitree-Go2-v0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--stage", choices=("before", "after"), default="after")
    parser.add_argument("--check-render", action="store_true")
    parser.add_argument("--task", help="Task for camera preflight; other runs use their training manifest")
    parser.add_argument("--telemetry-only", action="store_true", help="Run the same physics/CPG without camera capture")
    parser.add_argument("--probe-current", type=float, help="Diagnostic intervention: fix all four tonic currents in native neural units")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--warmup-seconds", type=float, default=1.)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--speed", type=float, default=.4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not all(math.isfinite(x) for x in (args.seconds, args.warmup_seconds, args.speed)):
        parser.error("Durations and speed must be finite")
    if args.seconds <= 0 or args.warmup_seconds < 0 or args.width < 320 or args.height < 180:
        parser.error("Invalid recording duration or resolution")
    if args.width % 2 or args.height % 2:
        parser.error("Video width and height must be even")
    if args.check_render and (args.telemetry_only or args.probe_current is not None):
        parser.error("Camera preflight cannot be combined with a controller intervention or telemetry-only")
    if args.probe_current is not None and (not math.isfinite(args.probe_current) or args.probe_current < 0):
        parser.error("Probe current must be finite and nonnegative")
    if (args.telemetry_only or args.probe_current is not None) and args.output.exists():
        parser.error("Diagnostic recordings require a new output directory; preserve the original rollout")
    if not args.check_render and args.manifest is None:
        parser.error("Supply --manifest, or use --check-render for the camera preflight")
    from modules.kit_startup import kit_first
    launcher_args = ["--viz", "none", "--device", args.device]
    if not args.telemetry_only:
        launcher_args += ["--enable_cameras", "--video"]
    with kit_first(launcher_args, force_headless=True):
        record(args)


def record(args):
    from importlib.metadata import version
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    from modules.lab_compat import as_torch
    from modules.drive_probe import apply_drive_probe, current_to_policy_action
    from modules.multiclock_registration import register_callback
    from modules.showcase_video import RGBWriter, spike_bin, video_step_stride
    from modules.training_capture import controller_snapshot, sha256, write_json

    register_callback()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint = None
    if args.check_render:
        task = args.task or "Izh-CPG-Flat-Unitree-Go2-v0"
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = .005, 4, 4
        cfg.motor_update_period_s = cfg.contact_sensor.update_period = .005
        cfg.height_scanner.update_period = .02
        cfg.reflex_h_s, cfg.neural_h_s, cfg.spike_g_s = .001, .00005, .0001
        cfg.cpg_topology, cfg.cpg_coupling_strength = "full", .1
        cfg.enable_reflex_network, cfg.enable_exteroception = True, False
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest["status"] != "completed":
            raise ValueError("Training has not completed; no final comparison is available")
        task = manifest_task(manifest)
        if args.task is not None and args.task != task:
            raise ValueError("Task override differs from the training manifest")
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        configure_controller(cfg, manifest["controller"])
        key = "initial" if args.stage == "before" else "final"
        checkpoint = Path(manifest[key + "_checkpoint"])
        if sha256(checkpoint) != manifest[key + "_sha256"]:
            raise ValueError("Checkpoint hash differs from the training manifest")

    cfg.scene.num_envs, cfg.seed, cfg.sim.device = 1, args.seed, args.device
    cfg.debug_vis = cfg.eval_mode = cfg.enable_curriculum = False
    cfg.episode_length_s = args.seconds + args.warmup_seconds + 5.
    cfg.events.push_robot = cfg.events.resample_commands = None
    cfg.commands.sample_heading_tracking_envs = cfg.commands.sample_standing_still_envs = False
    cfg.commands.lin_vel_x_ranges = (args.speed, args.speed)
    cfg.commands.lin_vel_y_ranges = cfg.commands.ang_vel_z_ranges = (0., 0.)
    cfg.observation_noises.enable = False
    cfg.observation_noise_model = cfg.action_noise_model = None
    cfg.viewer.eye, cfg.viewer.lookat = (1.7, -2.1, 1.5), (0., 0., .3)
    cfg.viewer.origin_type = "world"
    cfg.viewer.resolution = (args.width, args.height)
    # Renderer-backed capture works headless without the optional Kit visualizer.
    cfg.video_recorder = (None if args.telemetry_only else VideoRecorderCfg(
        backend_source="renderer", window_width=args.width, window_height=args.height))
    args.output.mkdir(parents=True, exist_ok=True)
    raw = gym.make(task, cfg=cfg, render_mode=None if args.telemetry_only else "rgb_array")
    try:
        base = raw.unwrapped
        policy_s = float(base.step_dt)
        if args.telemetry_only:
            stride, frame_count = 1, 0
            total_ticks = round(args.seconds / policy_s)
            if total_ticks < 1 or not math.isclose(total_ticks * policy_s, args.seconds, abs_tol=1e-8):
                raise ValueError("Telemetry duration must be an integer number of policy steps")
        else:
            stride = video_step_stride(policy_s, args.fps)
            frame_count = round(args.seconds * args.fps)
            if frame_count < 2 or not math.isclose(frame_count / args.fps, args.seconds, abs_tol=1e-8):
                raise ValueError("Duration must contain an integer number of video frames, at least two")
            total_ticks = (frame_count - 1) * stride
        warmup_steps = round(args.warmup_seconds / policy_s)
        if not math.isclose(warmup_steps * policy_s, args.warmup_seconds, abs_tol=1e-8):
            raise ValueError("Warmup duration must be divisible by the policy period")
        if args.check_render:
            obs, _ = raw.reset()
            env = None
            policy = lambda observation: torch.zeros((1, int(base.cfg.action_space)), device=base.device)
        else:
            agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
            agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
            agent_cfg.device = args.device
            env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=base.device)
            runner.load(str(checkpoint), map_location=base.device)
            policy = runner.get_inference_policy(device=base.device)
            obs = env.get_observations()
        base.episode_length_buf.zero_()
        core = base.cpg._izh
        probe_action = None
        if args.probe_current is not None:
            if getattr(base.cfg, "cpg_fixed_current", None) is not None:
                raise ValueError("Drive-action intervention is only defined for the original free-drive controller")
            probe_action = current_to_policy_action(args.probe_current, current_gain=core.cfg.current_gain,
                omega_range=base.cpg.cfg.omega_range, action_scale=base.cfg.action_scale)
            if agent_cfg.clip_actions is not None and abs(probe_action) > agent_cfg.clip_actions:
                raise ValueError("The RSL action clip would prevent the requested probe current")
            print(f"[CPG] DIAGNOSTIC INTERVENTION: tonic I={args.probe_current:g}, drive action={probe_action:g}; frozen policy weights", flush=True)
        raw_policy_actions = torch.zeros((1, int(base.cfg.action_space)), device=base.device)

        def step():
            nonlocal obs, raw_policy_actions
            with torch.inference_mode():
                raw_policy_actions = policy(obs).clone()
                action = raw_policy_actions if probe_action is None else apply_drive_probe(raw_policy_actions, probe_action)
                if env is None:
                    obs, _, terminated, truncated, _ = raw.step(action)
                    done = bool((terminated | truncated)[0])
                else:
                    obs, _, dones, _ = env.step(action)
                    done = bool(dones[0])
            if done:
                base.episode_length_buf.zero_()
            return done

        for _ in range(warmup_steps):
            step()
        # Initialize the annotator and shaders before creating the final stream.
        for attempt in range(0 if args.telemetry_only else 40):
            frame = raw.render()
            if frame is not None and np.asarray(frame).ndim == 3 and np.ptp(np.asarray(frame)) > 5:
                break
            if attempt % 10 == 0:
                print(f"[CPG] Camera warmup {attempt + 1}/40", flush=True)
        else:
            if not args.telemetry_only:
                raise RuntimeError("The camera returned blank frames. Camera preflight failed.")

        columns = {key: [] for key in ("time_s", "spikes", "contacts", "phase", "phase_valid", "vx",
                   "episode_resets", "numerical_failure", "frame_step", "command_valid", "standing_hold",
                   "actions", "raw_policy_actions", "omega", "neural_current", "neural_time_ms", "joint_target", "joint_pos", "root_pos_w")}
        previous = core.spike_count[0].detach().cpu().numpy().copy()
        resets, camera_eye = 0, None

        def sample(tick, done, first=False):
            nonlocal previous, resets
            counts = core.spike_count[0].detach().cpu().numpy().copy()
            spikes = np.full(8, np.nan, np.float32) if first else spike_bin(counts, previous, done)
            previous = counts
            resets += int(done)
            contacts = (torch.linalg.vector_norm(as_torch(base._contact_sensor.data.net_forces_w)[0, base._feet_ids], dim=-1) > 1.).float().cpu().numpy()
            if done:
                contacts[:] = np.nan  # Returned state follows an automatic reset.
            row = (tick * policy_s, spikes, contacts, base.cpg._theta[0].cpu().numpy().copy(),
                   base.cpg.phase_valid[0].cpu().numpy().copy(), float(as_torch(base._robot.data.root_lin_vel_b)[0, 0]),
                   resets, bool(core.numerical_failure[0]), tick, bool(base._command_valid[0]),
                   bool(base.cfg.hold_standing_until_cpg_valid and not base._command_valid[0]),
                   base._actions[0].detach().cpu().numpy().copy(), raw_policy_actions[0].detach().cpu().numpy().copy(),
                   base.cpg._omega[0].cpu().numpy().copy(),
                   core.current[0].cpu().numpy().copy(), float(core.time_ms[0]), base._processed_actions[0].cpu().numpy().copy(),
                   as_torch(base._robot.data.joint_pos)[0].cpu().numpy().copy(),
                   as_torch(base._robot.data.root_pos_w)[0].cpu().numpy().copy())
            for key, value in zip(columns, row):
                columns[key].append(value)

        def camera_frame():
            nonlocal camera_eye
            from isaacsim.core.rendering_manager import ViewportManager
            position = as_torch(base._robot.data.root_pos_w)[0].detach().cpu().numpy()
            if not np.isfinite(position).all():
                raise RuntimeError("Nonfinite robot position; recording stopped")
            desired = position + np.array([1.7, -2.1, 1.15])
            camera_eye = desired if camera_eye is None else .85 * camera_eye + .15 * desired
            target = position + np.array([0., 0., .06])
            ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=camera_eye.tolist(), target=target.tolist())
            callbacks = base._physics_apply_count
            image = np.asarray(raw.render())
            if base._physics_apply_count != callbacks:
                raise RuntimeError("Rendering unexpectedly advanced the CPG")
            if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8:
                raise RuntimeError(f"Invalid simulator RGB frame: {image.shape}/{image.dtype}")
            if image.shape[:2] != (args.height, args.width):
                raise RuntimeError(f"Camera resolution {image.shape[:2]} differs from requested {(args.height, args.width)}")
            return np.ascontiguousarray(image[:, :, :3])

        started = time.perf_counter()
        sample(0, False, first=True)
        stream = nullcontext(None) if args.telemetry_only else RGBWriter(args.output / "robot.mp4", args.width, args.height, args.fps)
        with stream as writer:
            if writer is not None:
                writer.write(camera_frame())
            for tick in range(1, total_ticks + 1):
                done = step()
                sample(tick, done)
                if writer is not None and tick % stride == 0:
                    writer.write(camera_frame())
                    if writer.frames % args.fps == 0:
                        print(f"[CPG] {args.stage}: {writer.frames}/{frame_count} frames", flush=True)
                if writer is None and tick % max(1, round(.2 / policy_s)) == 0:
                    print(f"[CPG] t={tick * policy_s:.1f}/{args.seconds:g}s "
                          f"phases={int(columns['phase_valid'][-1].sum())}/4 "
                          f"standing={columns['standing_hold'][-1]} I={columns['neural_current'][-1].tolist()}", flush=True)
        np.savez_compressed(args.output / "telemetry.npz", **{key: np.asarray(value) for key, value in columns.items()})
        write_json(args.output / "metadata.json", {
            "schema": 1, "stage": "camera_preflight" if args.check_render else args.stage,
            "checkpoint": str(checkpoint) if checkpoint else None, "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
            "controller": controller_snapshot(base), "seed": args.seed, "speed_m_s": args.speed,
            "task": task,
            "probe": None if probe_action is None else {"kind": "fixed_tonic_current", "current": args.probe_current,
                "policy_action_value": probe_action, "indices": [8, 9, 10, 11], "scope": "diagnostic intervention; not original trained-policy performance"},
            "video_available": not args.telemetry_only,
            "hold_standing_until_cpg_valid": bool(base.cfg.hold_standing_until_cpg_valid),
            "policy_s": policy_s, "warmup_s": args.warmup_seconds, "fps": args.fps, "capture_stride": stride,
            "frame_count": 0 if args.telemetry_only else frame_count, "resolution": [args.width, args.height], "episode_resets": resets,
            "wall_seconds": time.perf_counter() - started,
            "video_sha256": None if args.telemetry_only else sha256(args.output / "robot.mp4"),
            "telemetry_sha256": sha256(args.output / "telemetry.npz"),
            "spike_semantics": "counts per policy interval; reset intervals are NaN, not zero spikes",
            "foot_order": ["FL", "FR", "RL", "RR"], "contact_threshold_N": 1., "playback": "model_time",
            "software": {key: version(key) for key in ("isaacsim", "isaaclab", "rsl-rl-lib", "torch")},
        })
        print(f"[CPG] Recording saved: {args.output.resolve()}", flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
