"""Audit one matched45 evaluation bank and summarize first-episode outcomes.

Estimand: paired difference in strict success probabilities, equally weighted
over the six hold durations and the observed terrain strata. Environments and
hold durations are repeated measurements, never independent training runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np


KINDS = ("izh", "phase", "gru", "snn")
HOLDS = ("hold1", "hold2", "hold3", "hold4", "hold6", "hold10")
RATES = {"strict_success": "success", "walking_success": "walking_success", "exposure": "exposure"}
DRAWS = 20000
BOOT_SEED = 17301


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite evaluation number")
    return value


def _integer(row, key, minimum=0):
    x = row.get(key)
    if type(x) is not int or x < minimum:
        raise ValueError(f"Invalid {key}")
    return x


def _read(data):
    doc = json.loads(data, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number)
    if not isinstance(doc, dict) or doc.get("interface") != "matched45":
        raise ValueError("Only matched45 trials are comparable. Report tonic88 separately.")
    if _integer(doc, "schema") != 1 or doc.get("complete") is not True:
        raise ValueError("Incomplete or unsupported evaluation")
    if doc.get("kind") not in KINDS or doc.get("terrain") not in ("rough", "flat"):
        raise ValueError("Invalid actor or terrain")
    if doc.get("training") not in ("clean", "robust"):
        raise ValueError("Invalid training regime")
    if type(doc.get("spike_feedback")) not in (int, float) or doc["spike_feedback"] not in (0., .1):
        raise ValueError("Invalid spike_feedback")
    for key in ("seed", "train_seed"):
        _integer(doc, key)
    for key in ("num_envs", "budget", "steps"):
        _integer(doc, key, 1)
    for key in ("checkpoint_sha256", "initial_robot"):
        if not isinstance(doc.get(key), str) or not re.fullmatch("[a-fA-F0-9]{64}", doc[key]):
            raise ValueError(f"Invalid {key}")
        doc[key] = doc[key].lower()
    names = doc.get("scenario_names")
    if (not isinstance(names, list) or not all(isinstance(s, str) and s.strip() for s in names)
            or len(set(names)) != len(names) or not {"clean", *HOLDS}.issubset(names)):
        raise ValueError("Require unique scenarios including clean and all six hold lengths")
    rows = doc.get("rows")
    if not isinstance(rows, list) or len(rows) != doc["num_envs"] * len(names):
        raise ValueError("Missing or extra evaluation rows")
    schedule = {}
    counts = {name: Counter() for name in names}
    reasons = {name: Counter() for name in names}
    for row in rows:
        if not isinstance(row, dict) or row.get("scenario") not in names:
            raise ValueError("Invalid scenario")
        scenario = row["scenario"]
        env, tick = _integer(row, "env_id"), _integer(row, "start_tick")
        if env >= doc["num_envs"] or tick >= doc["steps"] or (scenario, env) in schedule:
            raise ValueError("Invalid or duplicate (scenario, env_id) or start_tick")
        if tick == 0 or tick + 10 > doc["steps"]:
            raise ValueError("A prior packet and a complete longest hold are required")
        schedule[scenario, env] = tick
        if not all(type(row.get(field)) is bool for field in RATES.values()):
            raise ValueError("Outcomes and exposure must be JSON booleans")
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason.strip() or (reason == "success") != row["success"]:
            raise ValueError("Invalid success/reason pair")
        if row["success"] and not (row["walking_success"] and row["exposure"]):
            raise ValueError("Strict success requires exposure and walking success")
        attempted = _integer(row, "steps")
        if (attempted > doc["steps"] or (attempted > tick) != row["exposure"]
                or (row["success"] and attempted != doc["steps"])):
            raise ValueError("Inconsistent episode duration or exposure")
        counts[scenario]["episodes"] += 1
        for metric, field in RATES.items():
            counts[scenario][metric] += int(row[field])
        reasons[scenario][reason] += 1
    if any(t != schedule["clean", i] for (_, i), t in schedule.items()):
        raise ValueError("Each environment must share a start tick across scenarios")
    del doc["rows"]
    return doc, schedule, counts, reasons


def summarize(root):
    root = Path(root)
    files = sorted(root.rglob("evaluation.json"))
    if not files:
        raise ValueError("No evaluation.json files")
    common, first_schedule, initial, checkpoints, owners = None, None, {}, {}, {}
    trials, sources = {}, []
    for path in files:
        data = path.read_bytes()
        try:
            doc, schedule, counts, reasons = _read(data)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        meta = {k: doc[k] for k in ("training", "budget", "seed", "num_envs", "steps", "scenario_names", "spike_feedback")}
        for field in ("source_sha256", "training_source", "profile", "dt", "startup_ticks", "torch", "joint_names"):
            if field in doc:
                meta[field] = doc[field]
        if common is not None and meta != common:
            raise ValueError(f"Mixed training or evaluation protocol at {path}")
        common = meta
        training, terrain, kind = doc["train_seed"], doc["terrain"], doc["kind"]
        key = training, terrain, kind
        if key in trials:
            raise ValueError(f"Duplicate evaluation {key}")
        if first_schedule is None:
            first_schedule = schedule
        if first_schedule != schedule:
            raise ValueError(f"Unmatched schedule on {terrain}")
        if initial.setdefault(terrain, doc["initial_robot"]) != doc["initial_robot"]:
            raise ValueError(f"Unmatched initial_robot on {terrain}")
        run, digest = (training, kind), doc["checkpoint_sha256"]
        if checkpoints.setdefault(run, digest) != digest or owners.setdefault(digest, run) != run:
            raise ValueError(f"Checkpoint reused or changed for {run}")
        trials[key] = counts, reasons
        sources.append({
            "path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
            "train_seed": training, "kind": kind, "terrain": terrain, "checkpoint_sha256": digest,
        })

    seeds = sorted({k[0] for k in trials})
    terrains = sorted(initial)
    missing = set(itertools.product(seeds, terrains, KINDS)) - trials.keys()
    if missing:
        raise ValueError(f"Incomplete matched bank, missing {sorted(missing)[:5]}")

    def aggregate(kind, scenarios, selected_seeds=seeds, selected_terrains=terrains):
        # The complete cross product and equal n guarantee equal stratum weights.
        totals, why = Counter(), Counter()
        for seed, terrain in itertools.product(selected_seeds, selected_terrains):
            counts, reasons = trials[seed, terrain, kind]
            for scenario in scenarios:
                totals.update(counts[scenario])
                why.update(reasons[scenario])
        return {
            "episodes": totals["episodes"], "reasons": dict(sorted(why.items())),
            **{metric: totals[metric] / totals["episodes"] for metric in RATES},
        }

    by_kind = {}
    for kind in KINDS:
        by_kind[kind] = {
            "hold": aggregate(kind, HOLDS), "clean": aggregate(kind, ["clean"]),
            "by_terrain": {t: aggregate(kind, HOLDS, selected_terrains=[t]) for t in terrains},
            "by_scenario": {s: aggregate(kind, [s]) for s in common["scenario_names"]},
        }

    # Descriptive flags are not equivalence tests. A poor clean policy or
    # controls that never reach exposure make robustness rankings misleading.
    flags = []
    for kind in KINDS:
        base = by_kind[kind]["clean"]["strict_success"]
        if base < .8:
            flags.append(f"{kind}: clean strict success below 80%")
        if by_kind[kind]["hold"]["exposure"] < .8:
            flags.append(f"{kind}: fewer than 80% of trials reached the scheduled hold")
    for kind in ("phase", "gru"):
        if abs(by_kind["izh"]["clean"]["strict_success"] - by_kind[kind]["clean"]["strict_success"]) > .05000001:
            flags.append(f"izh vs {kind}: clean gap exceeds 5 percentage points")
    infer = len(seeds) >= 5
    draws = None
    if infer:
        draws = np.random.default_rng(BOOT_SEED).integers(len(seeds), size=(DRAWS, len(seeds)))
    contrasts = {}
    for other in KINDS[1:]:
        primary = other in ("phase", "gru")
        differences = np.array([
            aggregate("izh", HOLDS, [s])["strict_success"] - aggregate(other, HOLDS, [s])["strict_success"]
            for s in seeds
        ])
        result = {
            "primary": primary, "hold_difference": float(differences.mean()),
            "hold_difference_by_train_seed": dict(zip(map(str, seeds), differences.tolist())),
            "clean_difference": by_kind["izh"]["clean"]["strict_success"] - by_kind[other]["clean"]["strict_success"],
        }
        if infer:
            # The same seed indices are drawn for both actors and all conditions.
            alpha = .05 / 2 if primary else .05
            samples = differences[draws].mean(axis=1)
            lo, hi = np.quantile(samples, [alpha / 2, 1. - alpha / 2])
            result["interval"] = {
                "level": 1. - alpha, "lower": float(lo), "upper": float(hi),
                "scope": "Bonferroni, two primary contrasts" if primary else "exploratory",
                "degenerate": bool(lo == hi),
            }
        contrasts["izh_minus_" + other] = result

    return {
        "schema": 1, "interface": "matched45", "protocol": common, "train_seeds": seeds,
        "terrains": terrains, "initial_robot": initial, "hold_scenarios": list(HOLDS),
        "interpretation": "All first episodes including early failures. Differences are proportions "
                          "conditional on this evaluation bank. Pairing requires independent training "
                          "replicates across seeds. Small-sample intervals may have poor coverage.",
        "inference": "paired_seed_percentile_bootstrap" if infer else "descriptive_only",
        "bootstrap": {"seed": BOOT_SEED, "resamples": DRAWS} if infer else None,
        "clean_screen_warnings": flags, "outcomes": by_kind, "contrasts": contrasts, "sources": sources,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New report JSON file")
    args = parser.parse_args(argv)
    try:
        report = summarize(args.root)
        text = json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n"
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{report['inference']}, {len(report['train_seeds'])} training seeds. Saved {args.output}")


if __name__ == "__main__":
    main()
