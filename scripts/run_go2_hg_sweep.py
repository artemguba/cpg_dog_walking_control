"""Evaluate the two h/g slices on a frozen Go2 policy in Isaac Lab 3."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "exts" / "cpg")]
from modules.lab_compat import as_torch

from modules.hg_eval import (
    Criteria, G_CONTROL, G_SWEEP, H_CONTROL, H_REFINED, H_SWEEP,
    evaluate_episode, slice_verdict, summarize,
)

TASKS = {"izh": "Izh-CPG-Flat-Unitree-Go2-v0", "phase": "MultiClock-CPG-Flat-Unitree-Go2-v0"}
CLOCKS_MS = {"article": (5.0, 20.0, 5.0), "package": (1.0, 10.0, 1.0)}


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cell_key(pair):
    return f"h{pair[0]:g}_g{pair[1]:g}"


def refined_g_cell(pair):
    return H_CONTROL[0], pair[1]


def cells_to_run():
    return list(dict.fromkeys([H_CONTROL, H_REFINED, G_CONTROL, refined_g_cell(G_CONTROL),
                              *H_SWEEP, *G_SWEEP, *map(refined_g_cell, G_SWEEP)]))


def summarize_slices(output, count, criteria):
    results = {}
    for pair in cells_to_run():
        file = output / cell_key(pair) / "result.json"
        if file.is_file():
            result = json.loads(file.read_text(encoding="utf-8"))
            if result["pair_ms"] != list(pair) or len(result["episodes"]) != count:
                raise ValueError(f"Invalid completed cell in {file}")
            results[pair] = result["episodes"]

    missing = {"ok": None, "reason": "run_missing_or_error"}
    unresolved = {"cpg": missing, "gait": missing, "ending": "unavailable"}
    episodes = []
    summaries = []
    for series, pairs in (("h", H_SWEEP), ("g", G_SWEEP)):
        control = H_CONTROL if series == "h" else G_CONTROL
        control_fine = H_REFINED if series == "h" else refined_g_cell(G_CONTROL)
        for pair in pairs:
            current = []
            for index in range(count):
                def get(cell):
                    return results[cell][index] if cell in results else unresolved

                verdict = slice_verdict(series, get(pair), get(refined_g_cell(pair)),
                                        get(control), get(control_fine), criteria)
                row = {"series": series, "h_ms": pair[0], "g_ms": pair[1],
                       "episode": index, **verdict}
                episodes.append(row)
                current.append(row)
            row = {"series": series, "h_ms": pair[0], "g_ms": pair[1], "episodes": count}
            for metric in ("cpg", "gait", "joint"):
                row.update({f"{metric}_{key}": value for key, value in
                            summarize([item[metric] for item in current]).items()})
            summaries.append(row)
    write_json(output / "summary.json", summaries)
    write_json(output / "episodes.json", episodes)
    tmp = output / "summary.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    tmp.replace(output / "summary.csv")
    return summaries


def run_sweep(args, overrides):
    if args.plan:
        print(json.dumps({"h_sweep_ms": H_SWEEP, "g_sweep_ms": G_SWEEP,
                          "all_runs_including_controls_ms": cells_to_run()}, indent=2))
        return 0
    if args.checkpoint is None or not args.checkpoint.is_file():
        raise ValueError("Supply an existing trained Go2 RSL-RL checkpoint with --checkpoint.")
    if not all(math.isfinite(x) for x in (args.seconds, args.warmup, args.speed, args.speed_rmse)):
        raise ValueError("Duration, warm-up, speed and speed tolerance must be finite.")
    if args.num_envs < 1 or not 0 <= args.warmup < args.seconds:
        raise ValueError("Use positive num-envs and 0 <= warmup < seconds.")
    if args.speed <= 0 or args.speed_rmse <= 0:
        raise ValueError("The forward speed and its tolerance must be positive.")
    gain = args.gain if args.gain is not None else (0.1 if args.backend == "izh" else 2.0)
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("A g sweep requires positive coupling strength.")
    if any("=" not in option or option.startswith("--") for option in overrides):
        raise ValueError("Extra settings must be Hydra overrides such as env.enable_reflex_network=true.")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    criteria = Criteria(speed_rmse_max=args.speed_rmse)
    spec = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint),
        "task": TASKS[args.backend], "backend": args.backend, "topology": args.topology,
        "gain": gain, "clock_profile": args.clock_profile, "num_envs": args.num_envs,
        "seconds": args.seconds, "warmup": args.warmup, "speed": args.speed, "seed": args.seed,
        "device": args.device, "overrides": overrides, "criteria": asdict(criteria),
        "save_traces": args.save_traces,
        "code_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in (
            Path(__file__).resolve(), ROOT / "modules" / "hg_eval.py",
            ROOT / "modules" / "neural_clock.py", ROOT / "modules" / "multiclock_cpg.py",
            ROOT / "modules" / "izh_neurons.py",
            ROOT / "modules" / "kit_startup.py",
            ROOT / "modules" / "lab_compat.py",
        )},
    }
    # Ubuntu worker processes never share an output directory concurrently.
    import fcntl

    with (output / ".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another sweep is using this output directory.") from error
        return run_cells(output, spec, criteria, lock.fileno())


def run_cells(output, spec, criteria, lock_fd):
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != spec:
            raise ValueError("This output directory belongs to another sweep. Choose a new --output.")
    else:
        write_json(manifest, spec)

    errors = 0
    try:
        for pair in cells_to_run():
            cell = output / cell_key(pair)
            cell.mkdir(exist_ok=True)
            if (cell / "result.json").is_file():
                continue
            job = cell / "job.json"
            write_json(job, {**spec, "pair_ms": pair})
            (cell / "started.json").unlink(missing_ok=True)
            print(f"h={pair[0]:g} ms, g={pair[1]:g} ms", flush=True)
            with (cell / "isaac.log").open("w", encoding="utf-8") as log:
                run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(job)],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            if run.returncode or not (cell / "result.json").is_file():
                print(f"Cell failed. See {cell / 'isaac.log'}", file=sys.stderr, flush=True)
                errors += 1
                if not (cell / "started.json").is_file():
                    break
    finally:
        summarize_slices(output, spec["num_envs"], criteria)
    print(output / "summary.json")
    return int(errors > 0)


def verify_training_clocks(cfg, job):
    """Reject a known clock or model mismatch in the standard training sidecar."""
    import yaml

    sidecar = Path(job["checkpoint"]).parent / "params" / "env.yaml"
    sign = getattr(getattr(cfg, "cpg_config", None), "hip_y_left_sign", -1)
    if not sidecar.is_file():
        if sign == 1:
            raise ValueError("Go2 weights require params/env.yaml to verify hip_y_left_sign.")
        return
    saved = yaml.load(sidecar.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    # Unmarked training runs used the original mirrored hip offsets.
    trained_sign = (saved.get("cpg_config") or {}).get("hip_y_left_sign", "-1")
    if float(trained_sign) != sign:
        raise ValueError("Incompatible hip_y_left_sign in checkpoint. Use weights trained with matching geometry.")
    expected = {
        "cpg_backend": cfg.cpg_backend, "cpg_topology": cfg.cpg_topology,
        "motor_update_period_s": cfg.motor_update_period_s, "decimation": cfg.decimation,
        "enable_reflex_network": cfg.enable_reflex_network, "enable_exteroception": cfg.enable_exteroception,
        "reflex_h_s": cfg.reflex_h_s, "action_scale": cfg.action_scale,
    }
    if "sim" in saved and "dt" in saved["sim"]:
        if not math.isclose(float(saved["sim"]["dt"]), cfg.sim.dt):
            raise ValueError("Checkpoint physics step differs. Select the matching --clock-profile.")
    for sensor in ("contact_sensor", "height_scanner"):
        if sensor == "height_scanner" and not cfg.enable_exteroception:
            continue
        period = (saved.get(sensor) or {}).get("update_period")
        if period is not None and not math.isclose(float(period), getattr(cfg, sensor).update_period):
            raise ValueError(f"Checkpoint {sensor} period differs from the selected clock profile.")
    if saved.get("cpg_coupling_strength") not in (None, "null", "None"):
        expected["cpg_coupling_strength"] = cfg.cpg_coupling_strength
    for key, value in expected.items():
        if key not in saved:
            continue
        actual = saved[key]
        if isinstance(value, bool):
            matches = actual.lower() == str(value).lower()
        elif isinstance(value, (int, float)):
            matches = math.isclose(float(actual), value)
        else:
            matches = actual == value
        if not matches:
            raise ValueError(f"Checkpoint {key} is {actual!r}, evaluation uses {value!r}. "
                             "Select the matching task settings and training overrides.")


def run_worker(job_file):
    from modules.kit_startup import kit_first
    job = json.loads(job_file.read_text(encoding="utf-8"))
    with kit_first(["--viz", "none", "--device", job["device"]]):
        return run_kit_worker(job_file, job)


def run_kit_worker(job_file, job):
    from importlib.metadata import version

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli
    from isaaclab_tasks.utils.hydra import hydra_task_config
    from rsl_rl.runners import OnPolicyRunner

    from modules.multiclock_registration import register_callback
    from scripts.run_multiclock_smoke import integer_ratio

    folder = job_file.parent
    sys.argv = [sys.argv[0], "--viz", "none", "--device", job["device"], *job["overrides"]]
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    parser.set_defaults(task=job["task"], disable_fabric=False)
    launch_args, remaining = setup_preset_cli(parser)
    sys.argv = [sys.argv[0], *remaining]
    register_callback()

    @hydra_task_config(job["task"], "rsl_rl_cfg_entry_point")
    def evaluate(cfg, agent_cfg):
        physics, policy, motor = [ms * .001 for ms in CLOCKS_MS[job["clock_profile"]]]
        cfg.sim.dt, cfg.motor_update_period_s = physics, motor
        cfg.decimation = integer_ratio(policy, physics, "policy period")
        cfg.sim.render_interval = cfg.decimation
        cfg.contact_sensor.update_period = physics
        cfg.height_scanner.update_period = policy
        cfg.neural_h_s, cfg.spike_g_s = [ms * .001 for ms in job["pair_ms"]]
        cfg.cpg_topology, cfg.cpg_coupling_strength = job["topology"], job["gain"]
        if cfg.cpg_backend != job["backend"]:
            raise ValueError("Task and controller backend differ.")
        verify_training_clocks(cfg, job)
        steps = integer_ratio(job["seconds"], policy, "episode duration")
        cfg.episode_length_s = (steps + 1) * policy
        cfg.scene.num_envs = job["num_envs"]
        cfg.seed, cfg.debug_vis = job["seed"], False
        cfg.eval_mode = cfg.enable_curriculum = False
        cfg.events.push_robot = cfg.events.resample_commands = None
        cfg.commands.sample_standing_still_envs = cfg.commands.sample_heading_tracking_envs = False
        cfg.commands.lin_vel_x_ranges = (job["speed"], job["speed"])
        cfg.commands.lin_vel_y_ranges = cfg.commands.ang_vel_z_ranges = (0.0, 0.0)
        cfg.observation_noises.enable = False
        cfg.observation_noise_model = cfg.action_noise_model = None
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))

        with launch_simulation(cfg, launch_args):
            raw_env = gym.make(job["task"], cfg=cfg)
            try:
                env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
                base = env.unwrapped
                if not math.isclose(base.step_dt, policy) or not math.isclose(base.physics_dt, physics):
                    raise RuntimeError("Effective simulation clocks differ from the sweep profile.")
                runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=base.device)
                checkpoint = Path(job["checkpoint"])
                if file_hash(checkpoint) != job["checkpoint_sha256"]:
                    raise RuntimeError("Checkpoint changed after the sweep started.")
                runner.load(job["checkpoint"])
                if file_hash(checkpoint) != job["checkpoint_sha256"]:
                    raise RuntimeError("Checkpoint changed during loading.")
                policy_fn = runner.get_inference_policy(device=base.device)
                dump_yaml(str(folder / "env.yaml"), cfg)
                write_json(folder / "started.json", {"step_dt_s": base.step_dt, "physics_dt_s": base.physics_dt})
                trace, end_frames, ending = record_rollout(
                    env, base, policy_fn, steps, cfg.decimation, torch,
                )
                criteria = Criteria(**job["criteria"])
                episodes = [evaluate_episode(trace[:stop, i], base.physics_dt, job["warmup"],
                                             job["speed"], job["backend"], ending[i], criteria)
                            for i, stop in enumerate(end_frames)]
                if job["save_traces"]:
                    np.savez_compressed(folder / "trace.npz", trace=trace, end_frames=end_frames,
                                        physics_dt_s=base.physics_dt, ending=np.array(ending))
                write_json(folder / "result.json", {"pair_ms": job["pair_ms"], "episodes": episodes})
            finally:
                raw_env.close()

    evaluate()


def record_rollout(env, base, policy, steps, decimation, torch):
    """Sample both networks at the physics boundary before issuing the next target."""
    izh = base.cpg._izh
    if izh is not None and base.physics_dt * 1000 >= izh.cfg.burst_gap_ms:
        raise ValueError("Physics sampling must be faster than the minimum Izh burst gap.")
    count = base.num_envs
    total = steps * decimation
    data = torch.zeros((total, count, 16), dtype=torch.float32, device=base.device)
    end_frame = torch.full((count,), total, dtype=torch.long, device=base.device)
    end_kind = torch.zeros((count,), dtype=torch.int8, device=base.device)
    apply_action = base._apply_action
    frame = 0

    def sample_apply():
        nonlocal frame
        sample = data[frame]
        contact = as_torch(base._contact_sensor.data.net_forces_w)[:, base._feet_ids]
        sample[:, :4] = torch.linalg.vector_norm(contact, dim=-1)
        sample[:, 4:6] = as_torch(base._robot.data.root_lin_vel_b)[:, :2]
        sample[:, 6:10] = base.cpg._theta
        sample[:, 10] = base.cpg.valid
        sample[:, 11] = ~torch.isfinite(base.cpg._theta).all(dim=1)
        if izh is not None:
            sample[:, 11] = izh.numerical_failure
            sample[:, 12:] = izh.last_onset_ms / 1000
        frame += 1
        apply_action()

    with torch.inference_mode():
        obs, _ = env.reset()
        base.episode_length_buf.zero_()
        base._apply_action = sample_apply
        try:
            for step in range(steps):
                obs, _, done, _ = env.step(policy(obs))
                if frame != (step + 1) * decimation:
                    raise RuntimeError("Physics callback count differs from the configured decimation.")
                first = done.reshape(-1).bool() & (end_kind == 0)
                end_frame[first] = frame
                fell = base.reset_terminated.bool().reshape(-1)
                end_kind[first & fell] = 1
                end_kind[first & ~fell] = 2
                if hasattr(policy, "reset"):
                    policy.reset(done)
                if bool((end_kind != 0).all()):
                    break
        finally:
            base._apply_action = apply_action
    states = [("completed", "fall", "early_timeout")[x] for x in end_kind.cpu().tolist()]
    return data[:frame].cpu().numpy(), end_frame.cpu().numpy(), states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--plan", action="store_true", help="List the two slices and control runs without Isaac.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "go2_hg_sweep")
    parser.add_argument("--backend", choices=TASKS, default="izh")
    parser.add_argument("--topology", choices=("chain", "ring", "star", "full"), default="full")
    parser.add_argument("--gain", type=float)
    parser.add_argument("--clock-profile", choices=CLOCKS_MS, default="article")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--warmup", type=float, default=5.0)
    parser.add_argument("--speed", type=float, default=0.4, help="Forward velocity command in m/s.")
    parser.add_argument("--speed-rmse", type=float, default=0.2, help="Maximum planar tracking RMSE in m/s.")
    parser.add_argument("--save-traces", action="store_true", help="Also save per-physics-step NumPy traces.")
    args, overrides = parser.parse_known_args()
    if args.worker:
        run_worker(args.worker)
        return 0
    if overrides and overrides[0] == "--":
        overrides = overrides[1:]
    try:
        return run_sweep(args, overrides)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
