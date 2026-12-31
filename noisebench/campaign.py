"""Plan or serially execute matched Go2 training and paired evaluation.

By default no directory is created. Execution requires explicit --profile
and --updates. Re-running the identical command skips verified results.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys

from . import report
from .sensors import KINDS, cases, starts


def _load(path):
    if not path.is_file():
        raise ValueError(f"Incomplete run, missing {path}")
    return json.loads(path.read_bytes(), object_pairs_hook=report._unique,
                      parse_float=report._number, parse_constant=report._number)


def _write_once(path, data):
    text = json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if path.exists():
        if _load(path) != data:
            raise ValueError(f"Different content at {path}, use a new root")
    else:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)


def plan(args):
    seeds, terrains = args.seeds, args.terrains
    if len(set(seeds)) != len(seeds) or len(set(terrains)) != len(terrains):
        raise ValueError("Duplicate training seed or terrain")
    if min(*seeds, args.eval_seed) < 0 or max(*seeds, args.eval_seed) >= 2**31:
        raise ValueError("Seeds must be nonnegative 31-bit integers")
    if min(args.updates, args.train_envs, args.eval_envs) < 1:
        raise ValueError("Expected positive update and environment counts")
    root = args.root.resolve()
    scenarios = [c.name for c in cases(args.profile)]
    budget = args.train_envs * 48 * args.updates
    jobs = []
    worker = [sys.executable, "-m", "noisebench"]
    for seed, kind in itertools.product(seeds, KINDS):
        folder = root / "train" / str(seed) / kind
        common = dict(complete=True, kind=kind, train_seed=seed, training=args.training,
                      spike_feedback=args.spike_feedback, budget=budget)
        train = worker + ["train", "--kind", kind, "--seed", str(seed),
                          "--num-envs", str(args.train_envs), "--training", args.training,
                          "--updates", str(args.updates), "--spike-feedback", str(args.spike_feedback),
                          "--output", str(folder)]
        jobs.append(dict(mode="train", command=train, directory=str(folder), expect=common))
        for terrain in terrains:
            dest = root / "eval" / str(seed) / kind / terrain
            evaluate = worker + ["eval", "--kind", kind, "--seed", str(args.eval_seed),
                                 "--num-envs", str(args.eval_envs), "--terrain", terrain,
                                 "--profile", args.profile, "--checkpoint", str(folder / "policy.pt"),
                                 "--output", str(dest)]
            expect = dict(common, schema=1, interface="matched45", seed=args.eval_seed,
                          terrain=terrain, profile=args.profile, num_envs=args.eval_envs,
                          steps=125 if args.profile == "smoke" else 1500, scenario_names=scenarios)
            jobs.append(dict(mode="eval", command=evaluate, directory=str(dest), expect=expect))
    n = len(seeds) * len(KINDS)
    return {
        "schema": 1, "profile": args.profile, "training_jobs": n,
        "evaluation_jobs": n * len(terrains), "processes": len(jobs),
        "training_transitions": n * budget, "scenarios_per_evaluation": len(scenarios),
        "first_episodes": n * len(terrains) * args.eval_envs * len(scenarios), "jobs": jobs,
    }


def _verify(job, checkpoints, initial, schedule):
    folder, expected = Path(job["directory"]), job["expect"]
    train = job["mode"] == "train"
    path = folder / ("training.json" if train else "evaluation.json")
    doc = _load(path)
    if not isinstance(doc, dict):
        raise ValueError(f"Not a completion record: {path}")
    for k, v in expected.items():
        if type(doc.get(k)) is not type(v) or doc[k] != v:
            raise ValueError(f"Missing or inconsistent {k} at {path}")
    run = expected["train_seed"], expected["kind"]
    if train:
        policy = folder / "policy.pt"
        if not policy.is_file() or not policy.stat().st_size:
            raise ValueError(f"Missing or empty checkpoint {policy}")
        digest = hashlib.sha256(policy.read_bytes()).hexdigest()
        if doc.get("checkpoint_sha256") != digest or digest in checkpoints.values():
            raise ValueError(f"Invalid or reused checkpoint {policy}")
        checkpoints[run] = digest
        return
    if run not in checkpoints or doc.get("checkpoint_sha256") != checkpoints[run]:
        raise ValueError(f"Missing or mismatched training checkpoint for {path}")
    h = doc.get("initial_robot")
    if (not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
            or initial.setdefault(doc["terrain"], h) != h):
        raise ValueError(f"Unmatched initial pose for {path}")
    keys = set(itertools.product(doc["scenario_names"], range(doc["num_envs"])))
    if not isinstance(doc.get("rows"), list) or len(doc["rows"]) != len(keys):
        raise ValueError(f"Wrong first episode count for {path}")
    for row in doc["rows"]:
        if not isinstance(row, dict):
            raise ValueError(f"Malformed row in {path}")
        i = report._integer(row, "env_id")
        key = row.get("scenario"), i
        if not isinstance(key[0], str) or key not in keys or report._integer(row, "start_tick") != schedule[i]:
            raise ValueError(f"Duplicate or unmatched scheduled episode in {path}")
        keys.remove(key)
        if not all(type(row.get(k)) is bool for k in report.RATES.values()):
            raise ValueError(f"Missing outcome in {path}")
        t = report._integer(row, "steps")
        if (t > doc["steps"] or (t > schedule[i]) != row["exposure"]
                or not isinstance(row.get("reason"), str) or not row["reason"]
                or row["success"] != (row["reason"] == "success")
                or (row["success"] and (not row["walking_success"] or t != doc["steps"]))):
            raise ValueError(f"Inconsistent episode in {path}")


def execute(args, matrix):
    from .__main__ import provenance
    # Hash only source files here. A packaged checkout need not contain .git.
    matrix["source_sha256"] = provenance(revision=False)["source_sha256"]
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    state = root / "campaign.json"
    if not state.exists() and any(root.iterdir()):
        raise ValueError("Expected an empty directory or a matching campaign.json")
    _write_once(state, matrix)
    for mode, name in (("train", "training.json"), ("eval", "evaluation.json")):
        allowed = {Path(j["directory"]) / name for j in matrix["jobs"] if j["mode"] == mode}
        if set(root.rglob(name)) - allowed:
            raise ValueError(f"Unexpected {name} in campaign directory")
    schedule = starts(args.eval_envs, args.eval_seed, args.profile, "cpu").tolist()
    checkpoints, initial, pending = {}, {}, []
    # Audit every existing result before launching even the first missing job.
    for job in matrix["jobs"]:
        folder = Path(job["directory"])
        if folder.exists() and any(folder.iterdir()):
            _verify(job, checkpoints, initial, schedule)
        else:
            pending.append(job)
    if pending and (root / "report.json").exists():
        raise ValueError("Missing runs in a campaign with an existing report")
    print(f"Verified {len(matrix['jobs']) - len(pending)} jobs, pending {len(pending)}", flush=True)
    for j, job in enumerate(pending, 1):
        print(f"Job {j}/{len(pending)} {job['directory']}", flush=True)
        subprocess.run(job["command"], check=True)
        _verify(job, checkpoints, initial, schedule)
    if args.profile != "smoke":
        _write_once(root / "report.json", report.summarize(root / "eval"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=["smoke", "pilot", "primary", "stress"])
    p.add_argument("--seeds", type=int, nargs="+", default=[101])
    p.add_argument("--eval-seed", type=int, default=50001)
    p.add_argument("--training", choices=["clean", "robust"], default="robust")
    p.add_argument("--updates", type=int)
    p.add_argument("--train-envs", type=int, default=256)
    p.add_argument("--eval-envs", type=int, default=32)
    p.add_argument("--terrains", choices=["flat", "rough"], nargs="+", default=["flat", "rough"])
    p.add_argument("--spike-feedback", type=float, choices=[0., .1], default=0.)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if args.execute and (args.profile is None or args.updates is None):
        p.error("--execute requires explicit --profile and --updates")
    if args.profile is None:
        args.profile = "pilot"
    if args.updates is None:
        args.updates = 1000
    try:
        matrix = plan(args)
        print(json.dumps(matrix, indent=2), flush=True)
        if args.execute:
            execute(args, matrix)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
