"""Capture the actual policy before its first action and after RSL-RL learning."""
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def controller_snapshot(env):
    base = getattr(env, "unwrapped", env)
    cfg = base.cfg
    keys = ("cpg_backend", "neural_h_s", "spike_g_s", "cpg_topology", "cpg_coupling_strength",
            "enable_reflex_network", "enable_exteroception", "observe_cpg_design_parameters",
            "action_scale", "reflex_h_s", "motor_update_period_s", "decimation")
    result = {key: getattr(cfg, key) for key in keys}
    if getattr(cfg, "cpg_fixed_current", None) is not None:
        result["cpg_fixed_current"] = cfg.cpg_fixed_current
    result.update(physics_s=cfg.sim.dt, contact_sensor_s=cfg.contact_sensor.update_period,
                  height_scanner_s=cfg.height_scanner.update_period)
    design_keys = ("hip_y_left_sign", "hip_length", "thigh_length", "calf_length", "convergence_factor", "max_step_length",
                   "ground_clearance_range", "ground_penetration_range", "robot_height_range",
                   "mu_range", "omega_range", "use_fixed_initialization", "fixed_ground_clearance",
                   "fixed_ground_penetration", "fixed_robot_height")
    result["cpg_design"] = {key: getattr(cfg.cpg_config, key) for key in design_keys}
    izh = getattr(getattr(base, "cpg", None), "_izh", None)
    result["izh_config"] = asdict(izh.cfg) if izh is not None and is_dataclass(izh.cfg) else None
    return result


@contextmanager
def capture_training(manifest_path, runner_class=None):
    """Install a scoped hook; the standard RSL learn loop remains responsible for learning.

    Capture on the first alg.act call: the logger is initialized by then, and
    no action, normalization update from a rollout, or optimizer update has run.
    model_0.pt is deliberately not used as the pre-training policy.
    """
    if runner_class is None:
        from rsl_rl.runners import OnPolicyRunner
        runner_class = OnPolicyRunner
    path = Path(manifest_path).resolve()
    if path.exists():
        raise FileExistsError(f"Training manifest already exists: {path}. Use a new output directory.")
    original_learn = runner_class.learn
    state = {"schema": 1, "status": "waiting_for_runner", "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(path, state)

    def learn(runner, *args, **kwargs):
        if state["status"] != "waiting_for_runner":
            raise RuntimeError("One training manifest must describe exactly one learn() call")
        log_dir = getattr(getattr(runner, "logger", None), "log_dir", getattr(runner, "log_dir", None))
        if not log_dir:
            raise ValueError("An RSL-RL log directory is required to capture the policy")
        log_dir = Path(log_dir).resolve()
        initial = log_dir / "model_initial.pt"
        if initial.exists():
            raise FileExistsError(initial)
        requested = kwargs.get("num_learning_iterations", args[0] if args else None)
        if not isinstance(requested, int) or requested < 1:
            raise ValueError("A positive integer num_learning_iterations is required")
        state.update(status="learning", log_dir=str(log_dir), requested_iterations=requested,
                     initial_iteration=int(runner.current_learning_iteration), controller=controller_snapshot(runner.env))
        task = getattr(getattr(getattr(runner.env, "unwrapped", runner.env), "spec", None), "id", None)
        if task is not None:
            state["task"] = task
        original_act = runner.alg.act
        saved = False

        def act(*act_args, **act_kwargs):
            nonlocal saved
            if not saved:
                runner.save(str(initial), infos={"showcase_stage": "before_first_action"})
                state.update(initial_checkpoint=str(initial), initial_sha256=sha256(initial))
                write_json(path, state)
                saved = True
                print(f"[CPG] Initial policy saved before the first action: {initial}", flush=True)
            return original_act(*act_args, **act_kwargs)

        runner.alg.act = act
        try:
            result = original_learn(runner, *args, **kwargs)
            if not saved:
                raise RuntimeError("No policy action was observed; no valid before/after pair was captured")
            final = log_dir / f"model_{int(runner.current_learning_iteration)}.pt"
            if not final.is_file():
                raise FileNotFoundError(f"RSL-RL did not save its final checkpoint: {final}")
            state.update(status="completed", final_checkpoint=str(final), final_sha256=sha256(final),
                         final_iteration=int(runner.current_learning_iteration), completed_iterations=requested)
            write_json(path, state)
            return result
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            write_json(path, state)
            raise
        finally:
            runner.alg.act = original_act

    runner_class.learn = learn
    try:
        yield state
    finally:
        runner_class.learn = original_learn
