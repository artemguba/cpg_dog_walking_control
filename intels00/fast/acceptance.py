"""One-command fixed-controller acceptance on the target server."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tarfile

from ..protocol import ROOT
from ..storage import read_json, write_json

def execute(out, scale=False, cpu=False):
    results = dict(passed=False, mode="cpu" if cpu else "cuda", stages={})
    path = out / "acceptance.json"
    write_json(path, results)
    def stage(name, command):
        print(f"\n--- {name} ---", flush=True)
        started = time.monotonic()
        results["last_stage"] = name
        write_json(path, results)
        with (out / (name + ".log")).open("w") as log:
            proc = subprocess.Popen(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = proc.wait()
        elapsed = time.monotonic() - started
        results["stages"][name] = dict(seconds=elapsed, exit_code=code)
        write_json(path, results)
        if code:
            raise RuntimeError(f"Failed {name}. See {out / (name + '.log')}")
        return elapsed

    check = [sys.executable, "-m", "intels00.fast.validate_equivalence"]
    run = ["bash", "scripts/run_intels00.sh"]
    dev = "cpu" if cpu else "cuda:0"
    engine = "cpp" if cpu else "cuda"
    for suite in ("quick", "smoke"):
        report = out / f"neural_{suite}.json"
        stage("check_" + suite, [*check, "--suite", suite, "--device", dev, "--json", str(report)])
        if not read_json(report)["passed"]:
            raise RuntimeError("Neural validation failed")
    results["neural_speedup"] = read_json(out / "neural_smoke.json")["neural_speedup"]
    cache = out / "plans"
    timings = {}
    def batch(name, mode, backend, extra=()):
        d = out / name
        args = [*run, "--mode", mode, "--profile", "smoke", "--engine", backend,
                "--output", str(d), "--device", dev, *extra]
        elapsed = stage(name, args)
        status = read_json(d / "status.json")
        if not status["complete"] or not status["pairing_ok"]:
            raise RuntimeError(f"Incomplete or unpaired experiment: {name}")
        timings[name] = elapsed

    batch("offline", "neural", engine, ["--plan-dir", str(cache)])
    if not cpu:
        batch("native", "isaac", "native", ["--verify-reset"])
        for name, options in (("fast", []), ("cached", ["--plan-dir", str(cache)])):
            batch(name, "isaac", "cuda", options)
            report = out / (name + "_comparison.json")
            stage("compare_" + name, [*check, "--compare", str(out/"native"),
                                       str(out/name), "--json", str(report)])
            verdict = read_json(report)
            if not verdict["passed"] or not verdict["complete"]:
                raise RuntimeError(f"Failed replay verification: {name}")
        results["isaac_wall_speedup"] = timings["native"] / timings["fast"]
        results["offline_plus_isaac_wall_speedup"] = timings["native"] / (timings["offline"] + timings["cached"])
        results["isaac_rollout_speedup"] = read_json(out / "fast_comparison.json")["rollout_speedup"]
        if scale:
            # One 4 s pair at full batch size. This is a timing probe, not the full protocol.
            for backend in ("native", "cuda"):
                d = out / ("scale_" + backend)
                stage(d.name, [*run, "--mode", "isaac", "--profile", "smoke", "--engine", backend,
                               "--verify-reset", "--num-envs", "256", "--limit", "1", "--output", str(d)])
            report = out / "scale_comparison.json"
            stage("compare_scale", [*check, "--compare", str(out/"scale_native"), str(out/"scale_cuda"),
                                    "--partial", "--json", str(report)])
            verdict = read_json(report)
            if not verdict["passed"] or verdict["checked"] != 1:
                raise RuntimeError("Expected one matched scaling cell")
            results["one_cell_256_rollout_speedup"] = verdict["rollout_speedup"]
    results["passed"] = True
    write_json(path, results)
    print(json.dumps(results, indent=2))
    print("PASS: " + ("CPU neural only" if cpu else "CUDA + Isaac smoke replay") +
          ". Controller equivalence does not imply a successful gait.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="Fresh, empty result directory")
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--cpu", action="store_true", help="Neural CPU checks only, no Isaac/CUDA claims")
    choice.add_argument("--scale", action="store_true", help="Additionally compare one cell with 256 Go2 robots")
    args = cli.parse_args(argv)
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            cli.error("Use a new empty --output. No previous results were changed.")
    else:
        root = ROOT / "results/intels00"
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="acceptance_", dir=root))
    print("Output", out, flush=True)
    try:
        execute(out, args.scale, args.cpu)
    finally:
        # Keep raw arrays locally. This small, adjacent archive is sufficient for first-line diagnosis.
        archive = out.with_name(out.name + "_report.tar.gz")
        if archive.exists():
            archive = out / "acceptance_report.tar.gz"
        with tarfile.open(archive, "x:gz") as tar:
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.suffix in (".csv", ".log", ".json"):
                    tar.add(p, arcname=str(p.relative_to(out)))
        print("Report", archive, flush=True)

if __name__ == "__main__":
    main()
