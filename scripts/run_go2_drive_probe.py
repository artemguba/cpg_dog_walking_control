"""Compare a frozen policy with a fixed-current intervention, without PPO or video rendering."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.kit_startup import headless_environment
from modules.showcase_diagnostics import diagnose_job
from modules.training_capture import write_json
from scripts.run_go2_showcase import run_logged


def probe_command(job, output, settings, current=None):
    command = [sys.executable, "-u", "-X", "faulthandler", "scripts/render_go2_showcase.py",
               "--manifest", str(job / "training.json"), "--stage", "after", "--telemetry-only",
               "--output", str(output), "--seconds", str(settings["seconds"]),
               "--warmup-seconds", str(settings["warmup_seconds"]), "--seed", str(settings["seed"]),
               "--speed", str(settings["speed"]), "--device", settings["device"]]
    if current is not None:
        command += ["--probe-current", str(current)]
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--warmup-seconds", type=float, default=1.)
    parser.add_argument("--current", type=float, default=5.)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if not all(math.isfinite(x) for x in (args.seconds, args.warmup_seconds, args.current)):
        parser.error("Probe settings must be finite")
    if args.seconds <= 0 or args.warmup_seconds < 0 or args.current < 0:
        parser.error("Invalid duration or current")
    job = args.job.resolve()
    manifest = json.loads((job / "training.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["controller"]["cpg_backend"] != "izh":
        parser.error("A completed Izh CPG training job is required")
    if manifest["controller"].get("cpg_fixed_current") is not None:
        parser.error("This paired intervention targets the original free-drive policy, not the new tonic task")
    original = json.loads((job / "job.json").read_text(encoding="utf-8"))["settings"]
    policy_s = manifest["controller"]["physics_s"] * manifest["controller"]["decimation"]
    for label, seconds in (("Duration", args.seconds), ("Warmup", args.warmup_seconds)):
        if not math.isclose(round(seconds / policy_s) * policy_s, seconds, abs_tol=1e-8):
            parser.error(f"{label} must be divisible by the policy period ({policy_s:g} s)")
    settings = {"seconds": args.seconds, "warmup_seconds": args.warmup_seconds, "current": args.current,
                "seed": original["seed"], "speed": original["speed"], "device": args.device}
    output = (args.output or ROOT / "results" / ("drive_probe_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = headless_environment()
    environment["PYTHONUNBUFFERED"] = "1"
    report = {"scope": "paired input intervention on frozen weights; not a new trained controller or a gait success claim",
              "original_job": str(job), "settings": settings, "status": "running", "trials": {}}
    write_json(output / "probe_job.json", report)
    print(f"[CPG] Probe output: {output}", flush=True)
    try:
        for label, current in (("baseline", None), ("fixed_current", args.current)):
            run_logged(probe_command(job, output / label, settings, current), output / (label + ".log"), environment)
            result = diagnose_job(job, recording_directory=output / label)
            report["trials"][label] = result
            write_json(output / label / "diagnosis.json", result)
            write_json(output / "probe_job.json", report)
            print(f"[CPG] {label}: all-four phase valid={result['all_four_phase_valid_fraction']:.1%}, "
                  f"standing={result.get('standing_hold_fraction', float('nan')):.1%}, "
                  f"vx={result['mean_vx_m_s']:.4f} m/s, contacts={result['contact_transitions_FL_FR_RL_RR']}, "
                  f"mean I={[round(x, 3) for x in result['neural_current_mean']]}", flush=True)
        report["status"] = "completed"
        write_json(output / "probe_job.json", report)
        print(f"[CPG] PROBE COMPLETE: {output / 'probe_job.json'}", flush=True)
        print("[CPG] Read the two summaries above. Restored neural activity alone does not establish walking.", flush=True)
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        write_json(output / "probe_job.json", report)
        raise


if __name__ == "__main__":
    main()
