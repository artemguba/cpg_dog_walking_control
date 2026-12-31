"""Immutable experiment specification and event-level reference comparisons."""
from dataclasses import asdict, replace
import math
from pathlib import Path
import hashlib

import numpy as np

from modules.hg_eval import Criteria, circular_difference

GRAPHS = ("none", "chain", "ring", "star", "full")
# batch size, physical duration, excluded transient, finest joint reference, graphs
PROFILES = {
    "smoke": (4, 4., .8, (.1, .2), ("full",)),
    "pilot": (32, 6., 1.5, (.025, .05), ("ring", "full")),
    "boundary": (32, 6., 1.5, (.025, .05), GRAPHS),
    "full": (256, 10., 2., (.003125, .00625), GRAPHS),
}
METRICS = ("cpg", "gait")
ROOT = Path(__file__).resolve().parents[1]


def grid(profile):
    if profile == "smoke":
        return [[.4, .8], [.8, .8], [.8, 1.6]]
    if profile == "boundary":
        # Exploratory Go2 grid, separate from the pre-existing 62-pair study.
        # Keep the pilot duration, anchor and endpoints for a paired cross-check.
        hs, gs = [i / 20 for i in range(8, 17)], (.8, 1.6, 3.2)
    elif profile == "pilot":
        hs, gs = (.1, .2, .4, .8, 1.6), (.2, .8, 1.6, 3.2)
    else:
        hs = [.0125 * 2**i for i in range(9)]
        gs = [.025 * 2**i for i in range(10)]
    return [[h, g] for h in hs for g in gs if h <= g]


def corners(profile, refinements):
    h, g = PROFILES[profile][3]
    return [[[a*h / 2**i, b*g / 2**i] for a, b in ((1, 1), (2, 1), (1, 2), (2, 2))]
            for i in range(refinements + 1)]


def pairs(spec):
    return [list(p) for p in dict.fromkeys(tuple(x) for group in [*spec["corners"], spec["grid"]]
                                           for x in group)]


def key(topology, pair):
    h, g = pair
    return f"{topology}/h{h:.12g}_g{g:.12g}"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_spec(args):
    n, seconds, warmup, _, default_graphs = PROFILES[args.profile]
    n = args.num_envs if args.num_envs is not None else n
    seconds = args.seconds if args.seconds is not None else seconds
    warmup = args.warmup if args.warmup is not None else warmup
    graphs = list(args.topologies or default_graphs)
    if len(set(graphs)) != len(graphs):
        raise ValueError("Duplicate topology")
    if n < 1 or not 0 <= args.seed < 2**32:
        raise ValueError("Positive --num-envs and 32-bit unsigned --seed required")
    if not (math.isfinite(seconds) and 0 <= warmup < seconds and
            math.isclose(seconds/.02, round(seconds/.02), abs_tol=1e-8, rel_tol=0)):
        raise ValueError("Use 0 <= warmup < seconds and seconds divisible by 20 ms")
    if not (math.isfinite(args.gain) and args.gain >= 0 and 0 < args.current < 10 and
            math.isfinite(args.speed) and 0 < args.amplitude <= 1):
        raise ValueError("Invalid gain, current (0,10), speed or fixed amplitude (0,1]")
    if args.checkpoint and (args.mode != "isaac" or len(graphs) != 1):
        raise ValueError("Use one trained --topologies value with --mode isaac and --checkpoint")
    if args.mode == "isaac" and args.scheduler != "sync":
        raise ValueError("--scheduler applies to neural mode only")
    engine = getattr(args, "engine", "native")
    fast = engine != "native"
    verify = getattr(args, "verify_reset", False) or (fast and args.mode == "isaac")
    plan_dir = getattr(args, "plan_dir", None)
    if plan_dir and not fast:
        raise ValueError("--plan-dir requires --engine cuda or cpp")
    if verify and args.mode != "isaac":
        raise ValueError("--verify-reset requires --mode isaac")
    if args.checkpoint and (fast or verify):
        raise ValueError("Replay and reset audit require fixed actions, not a checkpoint")
    if fast and args.scheduler != "sync":
        raise ValueError("The reference scheduler is native only")
    if engine == "cpp" and args.mode != "neural":
        raise ValueError("Use --engine cpp for CPU neural testing. Isaac replay requires --engine cuda.")
    device = args.device or ("cuda:0" if args.mode == "isaac" or engine == "cuda" else "cpu")
    if fast and device.split(":")[0] != ("cuda" if engine == "cuda" else "cpu"):
        raise ValueError("Device incompatible with engine")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint:
        sidecar = checkpoint.parent / "params" / "env.yaml"
        if not checkpoint.is_file() or not sidecar.is_file():
            raise ValueError("Expected a trained tonic checkpoint with matching params/env.yaml")
    return dict(schema=1, mode=args.mode, profile=args.profile, topologies=graphs,
                num_envs=n, seconds=seconds, warmup=warmup, seed=args.seed,
                speed=args.speed, amplitude=args.amplitude, gain=args.gain, current=args.current,
                device=device, engine=engine, verify_reset=verify,
                plan_dir=str(plan_dir.resolve()) if plan_dir else None,
                scheduler=args.scheduler if args.mode == "neural" else "native",
                save_traces=not args.no_traces, grid=grid(args.profile),
                corners=corners(args.profile, args.refinements),
                criteria=asdict(Criteria(min_cycles=6)), ref_period=.005, ref_phase=.005,
                checkpoint=str(checkpoint) if checkpoint else None,
                checkpoint_sha256=digest(checkpoint) if checkpoint else None,
                env_yaml_sha256=digest(sidecar) if checkpoint else None)


def set_precision(cpg):
    """Keep regular clocks unchanged, only finer fractional ns grids need 1/8 ns."""
    from modules.neural_clock import NeuralClock
    cpg.clock = NeuralClock(cpg.h_s, cpg.g_s, cpg.num_envs, cpg.device, quantum_s=1.25e-10)


def controller_options(pair):
    # The stock constructor requires integer nanoseconds. Bootstrap with the
    # standard reference when later refinements need fractional nanoseconds.
    h, g = pair
    return dict(h_s=max(h, .003125) * .001, g_s=max(g, .00625) * .001)


def finish_clock(cpg, pair):
    if pair[0] < .003125 or pair[1] < .00625:
        cpg.h_s, cpg.g_s = (v*.001 for v in pair)
        set_precision(cpg)


def compare(value, ref, criteria):
    if ref["ok"] is not True:
        return {"ok": None, "reason": "reference_" + ref["reason"]}
    result = {"ok": value["ok"], "reason": value["reason"]}
    if "period_s" in value and "period_s" in ref:
        for metric in (value, ref):
            if (not np.isfinite(metric["period_s"]).all() or min(metric["period_s"]) <= 0
                    or not np.isfinite(metric["phase_cycles"]).all()):
                return {"ok": None, "reason": "invalid_metrics"}
        result.update(
            period_error=float(np.max(np.abs(np.asarray(value["period_s"]) / ref["period_s"] - 1))),
            phase_error=float(np.max(np.abs(circular_difference(value["phase_cycles"], ref["phase_cycles"])))),
        )
    if value["ok"] is True:
        # Only absorb round-off in a ratio or modulo at an inclusive boundary.
        eps = 8 * np.finfo(float).eps
        if result["period_error"] > criteria.period_error + eps:
            result.update(ok=False, reason="period_changed")
        elif result["phase_error"] > criteria.phase_error + eps:
            result.update(ok=False, reason="phase_changed")
        else:
            result.update(reason="preserved")
    return result


def resolve(levels, metric, spec):
    """Use the first resolved four-corner neighborhood for this replicate."""
    strict = replace(Criteria(**spec["criteria"]), period_error=spec["ref_period"], phase_error=spec["ref_phase"])
    history = []
    for level, group in enumerate(levels):
        if len(group) != 4:
            raise ValueError("Reference must contain exactly four corners")
        anchor = group[0][metric]
        evidence = [compare(ep[metric], anchor, strict) for ep in group[1:]]
        history.append(evidence)
        if all(x["ok"] is True for x in evidence):
            return level, anchor, history
    return None, None, history


def paired_outcome(episode, refs, criteria):
    result = {}
    for metric in METRICS:
        level, ref, _ = refs[metric]
        result[metric] = (compare(episode[metric], ref, criteria) if ref is not None else
                          dict(ok=None, reason="unresolved_reference"))
        result[metric]["refinement"] = level
    values = [x["ok"] for x in result.values()]
    result["joint"] = {"ok": False if False in values else None if None in values else True}
    return result
