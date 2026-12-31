"""INTELS 00. Paired burst and Go2 experiments. No implicit training."""
import argparse
import fcntl
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from .isaac import TASK
from .protocol import PROFILES, GRAPHS, ROOT, build_spec, pairs, digest
from .storage import make_job, read_cell, read_json, write_cell, write_json


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", choices=("isaac", "neural"), default="isaac")
    p.add_argument("--engine", choices=("native", "cuda", "cpp"), default="native",
                   help="native PyTorch, CUDA C++ (GPU) or C++ (neural CPU test)")
    p.add_argument("--verify-reset", action="store_true", help="Audit true PhysX velocities in fixed-action Isaac")
    p.add_argument("--plan-dir", type=Path, help="Fast neural writes controller plans. Fast Isaac reads matching plans.")
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--output", type=Path)
    p.add_argument("--topologies", nargs="+", choices=GRAPHS)
    p.add_argument("--device", help="Default cuda:0 in Isaac, cpu in neural")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--seed", type=int, default=50001, help="One batch seed. Replicate index pairs the runs.")
    p.add_argument("--seconds", type=float)
    p.add_argument("--warmup", type=float)
    p.add_argument("--current", type=float, default=5.)
    p.add_argument("--gain", type=float, default=.1)
    p.add_argument("--speed", type=float, default=.4)
    p.add_argument("--amplitude", type=float, default=.45, help="Fixed fore-aft action, before action_scale")
    p.add_argument("--checkpoint", type=Path, help="Trusted tonic v1 checkpoint with params/env.yaml")
    p.add_argument("--refinements", type=int, choices=range(4), default=0,
                   help="Additional reference levels. All requested corners are run, first resolved level used.")
    p.add_argument("--scheduler", choices=("sync", "reference"), default="sync", help="Neural only")
    p.add_argument("--no-traces", action="store_true", help="Omit per-frame NPZ files")
    p.add_argument("--limit", type=int, help="Run at most this many new cells, then stop")
    p.add_argument("--references-only", action="store_true", help="Stop after the reference corners")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="Print configuration without creating files")
    group.add_argument("--summarize", action="store_true", help="Rebuild tables using the existing output manifest")
    p.add_argument("--verify", action="store_true", help="Rehash all available traces")
    return p


def provenance(spec):
    files = sorted(path for root in ("intels00", "modules", "exts/cpg/cpg") for path in (ROOT / root).rglob("*.py"))
    files.append(ROOT / "intels00/fast/izh_cuda.cu")
    files.extend([ROOT / "scripts/run_go2_hg_sweep.py", ROOT / "scripts/run_intels00.sh"])
    sha = hashlib.sha256()
    for path in files:
        sha.update(f"{path.relative_to(ROOT)}={digest(path)}\n".encode())
    packages = {}
    for pkg in ("numpy", "torch", "isaaclab", "isaacsim", "rsl-rl-lib", "gymnasium", "warp-lang"):
        try:
            packages[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            packages[pkg] = None
    import torch
    device = torch.device(spec["device"])
    hardware = platform.machine()
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable in this Python. Check CPG_PYTHON and nvidia-smi.")
        hardware = torch.cuda.get_device_name(device)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(code_sha256=sha.hexdigest(), git_commit=commit, python=platform.python_version(),
                packages=packages, cuda=torch.version.cuda, hardware=hardware)


def execute(args, spec, out):
    manifest = out / "manifest.json"
    if args.summarize:
        if not manifest.exists():
            raise ValueError(f"Missing {manifest}")
        spec = read_json(manifest)
    else:
        spec["runtime"] = provenance(spec)
        if manifest.exists():
            old = read_json(manifest)
            if old != spec:
                keys = [k for k in set(old) | set(spec) if old.get(k) != spec.get(k)]
                raise ValueError(f"Output contains a different experiment ({', '.join(keys)}). Use another --output.")
        else:
            if any(path.name != ".lock" for path in out.iterdir()):
                raise ValueError("Output directory is not empty and has no manifest")
            write_json(manifest, spec)
    jobs = [make_job(out, spec, g, p) for g in spec["topologies"] for p in pairs(spec)]
    todo = []
    for job in jobs:
        data = read_cell(job)
        if data is not None:
            if args.verify and job["save_traces"] and digest(Path(job["folder"]) / "trace.npz") != data["trace_sha256"]:
                raise ValueError(f"Trace checksum mismatch: {job['folder']}")
        elif not args.references_only or job["pair_ms"] not in spec["grid"]:
            todo.append(job)
    if args.limit is not None:
        todo = todo[:args.limit]
    if not args.summarize:
        print(f"{len(todo)} cells queued / {len(jobs)} planned. Output {out}", flush=True)
        for job in todo:
            folder = Path(job["folder"])
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "job.json", job)
        if todo and spec["mode"] == "isaac":
            work = out / "queue.json"
            write_json(work, todo)
            # Kit fast shutdown may terminate the worker. Always check actual results.
            subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-m", "intels00.worker", str(work)],
                           cwd=ROOT, check=True, pass_fds=(args.lock_fd,))
            if any(read_cell(job) is None for job in todo):
                raise RuntimeError("Isaac exited before all queued cells finished. See the first Kit error.")
            work.unlink()
        elif todo:
            if spec.get("engine", "native") == "native":
                from .neural import run_neural
            else:
                from .fast.offline import run_fast as run_neural
            for job in todo:
                t = time.monotonic()
                result = run_neural(job)
                result["diagnostics"]["elapsed_wall_s"] = time.monotonic()-t
                write_cell(job, result)
    from .report import summarize
    summarize(out, spec)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    try:
        spec = None if args.summarize else build_spec(args)
        if spec:
            spec.update(task=TASK if args.mode == "isaac" else None, sample_ms=5., policy_ms=20.)
        if args.plan:
            count = len(pairs(spec)) * len(spec["topologies"])
            print(json.dumps({**spec, "batches": count, "replicates_total": count * spec["num_envs"]}, indent=2))
            return
        if args.summarize and not args.output:
            p.error("--summarize requires --output")
        suffix = ("_" + args.engine if args.engine != "native" else "_audit" if args.verify_reset else "")
        out = (args.output or ROOT / "results/intels00" / f"{args.mode}_{args.profile}{suffix}").resolve()
        if not args.summarize:
            out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                p.error("Another experiment is using this directory")
            args.lock_fd = lock.fileno()
            execute(args, spec, out)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
