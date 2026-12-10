"""Train unchanged Izh CPG Go2, record two rollouts, and assemble a 1080p film."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.training_capture import write_json
from modules.kit_startup import headless_environment
from modules.showcase_diagnostics import diagnose_job


def run_logged(command, log_path, environment):
    """Keep terminal progress and a complete log; do not orphan GPU children on Ctrl-C."""
    print("[CPG] " + subprocess.list2cmdline([str(x) for x in command]), flush=True)
    with Path(log_path).open("w", encoding="utf-8") as log:
        process = subprocess.Popen([str(x) for x in command], cwd=ROOT, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1,
                                   start_new_session=os.name == "posix")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            if process.poll() is None:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGINT)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
            raise
        finally:
            process.stdout.close()


def media_check(directory):
    import numpy as np
    from modules.showcase_video import RGBReader, RGBWriter, font
    font(22, True)  # Fail on missing Cyrillic fonts before starting a long run.
    path = directory / "encoder_check.mp4"
    with RGBWriter(path, 320, 180, 25) as writer:
        for color in ((100, 30, 200), (30, 180, 80)):
            frame = np.empty((180, 320, 3), dtype=np.uint8)
            frame[:] = color
            writer.write(frame)
    reader = RGBReader(path, 320, 180)
    try:
        frames = [np.asarray(reader.read()) for _ in range(2)]
        if np.abs(frames[0].astype(float) - frames[1]).mean() < 20:
            raise RuntimeError("MP4 encoder/decoder preflight failed")
    finally:
        reader.close()


def training_command(settings, output):
    tonic = settings.get("profile") == "tonic-forward"
    script = "scripts/train_go2_tonic.sh" if tonic else "scripts/train_go2_probe.sh"
    run_name = f"tonic_seed{settings['seed']}" if tonic else f"advisor_seed{settings['seed']}"
    return ["bash", script, "--num_envs", str(settings["num_envs"]),
            "--max_iterations", str(settings["iterations"]), "--seed", str(settings["seed"]),
            "--device", settings["device"], "--run_name", run_name,
            "--logger", "tensorboard", "--training-manifest", str(output / "training.json")]


def render_command(settings, output, stage):
    return [sys.executable, "-u", "-X", "faulthandler", "scripts/render_go2_showcase.py",
            "--manifest", str(output / "training.json"), "--stage", stage,
            "--output", str(output / stage), "--seconds", str(settings["seconds"]),
            "--warmup-seconds", str(settings["warmup_seconds"]), "--fps", str(settings["fps"]),
            "--speed", str(settings["speed"]), "--seed", str(settings["seed"]), "--device", settings["device"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("original", "tonic-forward"), default="original")
    parser.add_argument("--iterations", type=int, help="Default: original=1000, tonic-forward=200")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--warmup-seconds", type=float, default=1.)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--speed", type=float, default=.4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are refused")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Test the encoder and the real Go2 camera, then stop")
    mode.add_argument("--render-only", type=Path, help="Record again from a completed job, without retraining")
    mode.add_argument("--compose-only", type=Path, help="Rebuild the annotated film from existing recordings, without Isaac")
    mode.add_argument("--plan", action="store_true", help="Print settings without starting Isaac")
    args = parser.parse_args(argv)
    if args.iterations is None:
        args.iterations = 200 if args.profile == "tonic-forward" else 1000
    if args.compose_only:
        from modules.showcase_video import compose_movie
        print(compose_movie(args.compose_only.resolve()))
        return
    settings = {key: getattr(args, key) for key in ("iterations", "num_envs", "seconds", "warmup_seconds", "fps", "speed", "seed", "device", "profile")}
    if args.render_only:
        output = args.render_only.resolve()
        settings = json.loads((output / "job.json").read_text(encoding="utf-8"))["settings"]
        manifest = json.loads((output / "training.json").read_text(encoding="utf-8"))
        if manifest["status"] != "completed":
            parser.error("--render-only requires completed training; interrupted training is not silently restarted")
    else:
        output = (args.output or ROOT / "results" / ("showcase_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    if settings["iterations"] < 1 or settings["num_envs"] < 1:
        parser.error("Positive iteration and environment counts are required")
    if not all(math.isfinite(settings[key]) for key in ("seconds", "warmup_seconds", "speed")):
        parser.error("Durations and speed must be finite")
    if settings["seconds"] <= 0 or settings["warmup_seconds"] < 0:
        parser.error("Invalid recording duration")
    from modules.showcase_video import video_step_stride
    video_step_stride(.02, settings["fps"])
    frames = round(settings["seconds"] * settings["fps"])
    if frames < 2 or not math.isclose(frames / settings["fps"], settings["seconds"], abs_tol=1e-8):
        parser.error("Duration must contain an integer number of frames, at least two")
    if not math.isclose(round(settings["warmup_seconds"] / .02) * .02, settings["warmup_seconds"], abs_tol=1e-8):
        parser.error("Warmup duration must be divisible by 20 ms")
    if args.plan:
        print(json.dumps({"settings": settings, "output": str(output), "neural_h_s": .00005,
                          "spike_g_s": .0001, "training_command": training_command(settings, output)}, indent=2))
        return
    environment = headless_environment()
    environment["CPG_PYTHON"] = sys.executable
    environment.setdefault("ISAACLAB_ROOT", "/home/guba_av/IsaacLab3")
    environment["PYTHONUNBUFFERED"] = "1"
    if not args.render_only:
        output.mkdir(parents=True, exist_ok=False)
    print(f"[CPG] Output directory: {output}", flush=True)
    job = {"schema": 1, "settings": settings, "status": "preflight", "python": sys.executable,
           "isaaclab_root": environment["ISAACLAB_ROOT"],
           "graphics": {"headless": True, "livestream": 0, "display": None, "wayland_display": None}}
    try:
        job["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        job["git_commit"] = None
    write_json(output / "job.json", job)
    try:
        media_check(output)
        if not args.render_only:
            preflight = [sys.executable, "-u", "-X", "faulthandler", "scripts/render_go2_showcase.py",
                         "--check-render", "--output", str(output / "camera_check"), "--seconds", ".08",
                         "--warmup-seconds", "0", "--device", settings["device"], "--seed", str(settings["seed"])]
            if settings.get("profile") == "tonic-forward":
                preflight += ["--task", "Izh-CPG-Tonic-Flat-Unitree-Go2-v1"]
            run_logged(preflight, output / "camera_check.log", environment)
            check_metadata = output / "camera_check/metadata.json"
            if not check_metadata.is_file() or json.loads(check_metadata.read_text(encoding="utf-8"))["stage"] != "camera_preflight":
                raise RuntimeError("Camera process exited without a completed recording")
            if args.check_only:
                job["status"] = "camera_check_completed"
                write_json(output / "job.json", job)
                print("[CPG] Encoder, Cyrillic font, Go2 camera and stepping checks passed", flush=True)
                return
            job["status"] = "training"
            write_json(output / "job.json", job)
            run_logged(training_command(settings, output), output / "train.log", environment)
        manifest = json.loads((output / "training.json").read_text(encoding="utf-8"))
        if manifest["status"] != "completed":
            raise RuntimeError("Training exited without a completed checkpoint manifest")
        job["status"] = "recording"
        write_json(output / "job.json", job)
        for stage in ("before", "after"):
            run_logged(render_command(settings, output, stage), output / (stage + ".log"), environment)
            diagnosis = diagnose_job(output, stage)
            write_json(output / stage / "diagnosis.json", diagnosis)
            print(f"[CPG] {stage}: vx={diagnosis['mean_vx_m_s']:.4f} m/s, "
                  f"phases valid={diagnosis['all_four_phase_valid_fraction']:.1%}, "
                  f"contacts={diagnosis['contact_transitions_FL_FR_RL_RR']}", flush=True)
        from modules.showcase_video import compose_movie
        film = compose_movie(output)
        job["status"], job["video"] = "completed", str(film)
        write_json(output / "job.json", job)
        print(f"[CPG] VIDEO: {film}\n[CPG] PREVIEW: {output / 'preview.png'}", flush=True)
    except BaseException as error:
        job.update(status="failed", error=repr(error))
        write_json(output / "job.json", job)
        print(f"[CPG] Failed. Logs: {output}", file=sys.stderr, flush=True)
        if not (output / "training.json").exists():
            print("[CPG] Training was not started. The workflow has stopped; tail -f only watches the log.",
                  file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
