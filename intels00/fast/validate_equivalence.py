"""Strict checks for compiled Izh precomputation and first-episode Isaac replay.

The neural reference is the original MultiClockCPG.advance, on the same device
as the candidate. The directory check reads committed raw records, not summaries.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np

from ..protocol import GRAPHS, controller_options, corners, finish_clock, grid, key, pairs
from ..report import _initial_hashes, _load_initial
from ..storage import make_job, read_cell, read_json, write_json

DT = 0.005
MOTION_WIDTHS = dict(motion_root_pos_w=3, motion_root_quat_w=4, motion_joint_pos=12,
                     motion_joint_target=12, motion_foot_pos_w=12, motion_foot_target_local=12)


def _check(errors, label, reference, candidate, *, optional_period=False):
    """Report the first differing index and the largest finite discrepancy."""
    x, y = np.asarray(reference), np.asarray(candidate)
    if x.shape != y.shape or x.dtype != y.dtype:
        errors[label] = {"expected": f"{x.shape}/{x.dtype}", "actual": f"{y.shape}/{y.dtype}"}
        return
    same = x == y
    if label in ("initial_root_quat_w", "motion_root_quat_w"):
        # As in report.py, only a sign reversal of the entire quaternion
        # encodes an identical rotation. No tolerance for a changed component.
        same |= np.all(x == -y, axis=-1, keepdims=True)
    if optional_period:
        same |= np.isnan(x) & np.isnan(y)
    if np.all(same):
        return
    pos = np.unravel_index(np.argmin(same), x.shape)
    detail = dict(different=int(x.size - same.sum()), index=list(map(int, pos)),
                  expected=str(x[pos]), actual=str(y[pos]))
    if np.issubdtype(x.dtype, np.number):
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.any():
            detail["max_abs_finite"] = float(np.max(np.abs(x[mask].astype(float) - y[mask])))
    errors[label] = detail


def _initial_cpg(graph, pair, n, device, seed):
    import torch

    from modules.cpg import CPGCfg
    from modules.drive_probe import current_to_policy_action
    from modules.multiclock_cpg import MultiClockCPG

    cfg = CPGCfg()
    cfg.use_fixed_initialization = True
    cpg = MultiClockCPG(
        device=device, num_envs=n, backend="izh", topology=graph, config=cfg,
        coupling_strength=.1, izh_config={"seed": seed}, **controller_options(pair),
    )
    finish_clock(cpg, pair)
    cpg._izh.generator.manual_seed(seed)
    cpg.reset(torch.arange(n, device=device))
    action = torch.zeros(n, 12, device=device)
    action[:, :4] = .45
    action[:, 8:] = current_to_policy_action(5., current_gain=cpg._izh.cfg.current_gain,
                                            omega_range=cpg.cfg.omega_range, action_scale=.5)
    cpg.latch_actions(action * .5)
    return cpg


def _observables(cpg):
    return dict(r=cpg._r, r_dot=cpg._r_dot, r_ddot=cpg._r_ddot, theta=cpg._theta,
                theta_dot=cpg._theta_dot, phase_valid=cpg.phase_valid,
                last_onset_ms=cpg._izh.last_onset_ms, period_ms=cpg._izh.period_ms,
                numerical_failure=cpg._izh.numerical_failure,
                integration_count=cpg.clock.integration_count, delivery_count=cpg.clock.delivery_count)


def check_case(graph, pair, frames, device="cpu", num_envs=4, seed=50001):
    """Validate all 5 ms boundaries, including the final one; synchronize timings."""
    import torch

    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or frames < 1:
        raise ValueError("Check requires cpu or cuda and a positive frame count")
    if num_envs < 1 or not 0 <= seed < 2**32:
        raise ValueError("Expected a positive batch size and a 32-bit unsigned seed")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select the Isaac Python environment or --device cpu for CPU checks.")
    from .precompute_cpg import precompute

    engine = "cuda" if device.type == "cuda" else "cpp"

    def now():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    discrepancies = {}
    with torch.inference_mode():
        baseline = _initial_cpg(graph, pair, num_envs, device, seed)
        candidate = _initial_cpg(graph, pair, num_envs, device, seed)
        begin = now()
        plan = precompute(candidate, frames, engine)
        compiled_s = now() - begin
        for field in ("v", "u", "current"):
            _check(discrepancies, "initial_" + field,
                   getattr(baseline._izh, field).cpu().numpy(), getattr(candidate._izh, field).cpu().numpy())
        reference = {name: x.new_empty((frames, *x.shape)) for name, x in _observables(baseline).items()}
        begin = now()
        for i in range(frames):
            baseline.advance(DT)
            for name, x in _observables(baseline).items():
                reference[name][i].copy_(x)
        reference_s = now() - begin
        for name, value in reference.items():
            _check(discrepancies, name, value.cpu().numpy(), getattr(plan, name).cpu().numpy(),
                   optional_period=(name == "period_ms"))
        return dict(cell=key(graph, pair), frames=frames, num_envs=num_envs, engine=engine,
                    reference_s=reference_s, compiled_s=compiled_s, seed=seed,
                    current_actual=float(baseline._izh.current[0, 0]),
                    bursts=int(baseline._izh.burst_count.sum()), valid_samples=int(reference["phase_valid"].sum()),
                    errors=discrepancies, passed=not discrepancies)


def cases(suite):
    if suite == "smoke":
        for pair in pairs(dict(grid=grid("smoke"), corners=corners("smoke", 0))):
            yield "full", pair, 800
    elif suite == "quick":
        # Equal clocks, frame cuts, long deliveries, every graph, and 390.625 ns.
        for graph, pair in zip(GRAPHS, ([.2, .2], [.4, .8], [.8, 1.6], [1.6, 12.8], [.1, .2])):
            yield graph, pair, 100
        yield "ring", [.65, .8], 100  # Non-dividing clocks on the exploratory grid.
        yield "full", corners("full", 3)[-1][0], 1
    else:
        raise ValueError(f"Unknown suite {suite}")


def _records(root, spec, graph, pair):
    job = make_job(root, spec, graph, pair)
    result = read_cell(job)
    if result is None:
        raise ValueError(f"Missing result in {job['folder']}")
    trace = Path(job["folder"]) / "trace.npz"
    if not all(_initial_hashes(result)):
        raise ValueError(f"Missing initial state signatures in {trace}")
    # Checks SHA256 of the entire archive and each group of initial states,
    # along with shape, floating dtype, finite values and nonzero quaternions.
    _load_initial(trace.parent, result, spec)
    if result["diagnostics"]["engine"] != spec["engine"]:
        raise ValueError(f"Controller engine mismatch at {trace}")
    if result["diagnostics"].get("reset_observations_verified") is not True:
        raise ValueError(f"Missing policy/critic reset verification at {trace}")
    n, frames = spec["num_envs"], result["diagnostics"]["frames"]
    if not (0 < frames <= round(spec["seconds"] / DT) and frames % 4 == 0):
        raise ValueError(f"Invalid frame count at {trace}")
    with np.load(trace, allow_pickle=False) as archive:
        data = dict(archive)
    if data["trace"].shape != (frames, n, 16) or data["end_frames"].shape != (n,):
        raise ValueError(f"Invalid record dimensions at {trace}")
    stops = data["end_frames"]
    if (np.any(stops <= 0) or np.any(stops % 4) or stops.max() != frames or
            not np.array_equal(data["first_episode"], np.arange(frames)[:, None] < stops[None, :])):
        raise ValueError(f"Invalid first-episode boundaries at {trace}")
    if not np.array_equal(data["time_s"], np.arange(frames) * DT):
        raise ValueError(f"Time grid mismatch at {trace}")
    live = data["first_episode"]
    if live.dtype != np.bool_:
        raise ValueError(f"Invalid live mask at {trace}")
    for name, shape in (("current", (4,)), ("joint_targets", (12,)),
                        ("clock_counts", (2,)), ("command_valid", ())):
        if data[name].shape != (frames, n, *shape) or not np.isfinite(data[name][live]).all():
            raise ValueError(f"Invalid {name} at {trace}")
    for name in ("action_raw", "action_applied"):
        if data[name].shape != (frames // 4, n, 20) or not np.isfinite(data[name][live[::4]]).all():
            raise ValueError(f"Invalid {name} at {trace}")
    kin_n = min(n, 4) if spec["profile"] == "smoke" else 0
    expected_motion = set(MOTION_WIDTHS) if kin_n else set()
    if ({k for k in data if k.startswith("motion_")} != expected_motion
            or result["diagnostics"]["motion_envs"] != kin_n):
        raise ValueError(f"Incomplete or unexpected motion record at {trace}")
    if kin_n:
        for name, width in MOTION_WIDTHS.items():
            if (data[name].shape != (frames, kin_n, width)
                    or not np.isfinite(data[name][live[:, :kin_n]]).all()):
                raise ValueError(f"Invalid {name} at {trace}")
    samples = data["trace"][live]
    onsets = samples[:, 12:]
    if not np.isfinite(samples[:, :12]).all() or not (np.isfinite(onsets) | np.isneginf(onsets)).all():
        raise ValueError(f"Nonfinite physics or invalid burst times at {trace}")
    if "physx_initial_root_velocity_w" not in data:
        raise ValueError(f"Missing PhysX reset audit in {trace}. Run both arms with reset verification.")
    velocity = data["physx_initial_root_velocity_w"]
    if (velocity.shape != (n, 6) or np.any(velocity != 0)
            or not np.array_equal(data["reset_physx_vel_w"], velocity)):
        raise ValueError(f"Invalid initial PhysX velocity at {trace}")
    observed = data["reset_observed_vel_b"]
    if observed.shape != (n, 6) or not np.isfinite(observed).all():
        raise ValueError(f"Invalid reset observations at {trace}")
    for offset, name in ((0, "initial_root_lin_vel_b"), (3, "initial_root_ang_vel_b")):
        if data[name].shape != (n, 3) or np.any(data[name] != 0):
            raise ValueError(f"Nonzero {name} at {trace}. Run both arms with reset verification.")
        # A stale cache may differ *between* runs. Its two audit records
        # must agree within each run and the actual PhysX state must be at rest.
        if not np.array_equal(data["cached_" + name], observed[:, offset:offset + 3]):
            raise ValueError(f"Inconsistent cached {name} at {trace}")
    for i, episode in enumerate(result["episodes"]):
        if episode["ending"] != data["ending"][i] or not {"cpg", "rhythm", "gait"} <= episode.keys():
            raise ValueError(f"Incomplete or inconsistent episode {i} at {trace}")
        if episode["ending"] == "completed" and stops[i] != round(spec["seconds"] / DT):
            raise ValueError(f"Truncated completed episode {i} at {trace}")
    return result, data


def _compare_records(a, b):
    """Drop post-auto-reset data, including actions of subsequent episodes."""
    (ra, x), (rb, y) = a, b
    errors = {}
    for field in ("time_s", "ending", "end_frames", "first_episode", "initial_v", "initial_u",
                  "initial_root_pos_w", "initial_root_quat_w", "initial_root_lin_vel_b",
                  "initial_root_ang_vel_b", "initial_joint_pos", "initial_joint_vel"):
        _check(errors, field, x[field], y[field])
    if not {"time_s", "first_episode", "end_frames"} & errors.keys():
        live = x["first_episode"]
        for field in ("clock_counts", "command_valid", "current", "joint_targets", "action_raw", "action_applied"):
            mask = live[::4] if field.startswith("action_") else live
            _check(errors, field, x[field][mask], y[field][mask])
        for field in MOTION_WIDTHS:
            if field in x:
                mask = live[:, :x[field].shape[1]]
                _check(errors, field, x[field][mask], y[field][mask])
        left, right = x["trace"][live], y["trace"][live]
        for field, p, q in (("forces", 0, 4), ("body_velocity", 4, 6), ("theta", 6, 10),
                            ("valid", 10, 11), ("failure", 11, 12), ("burst_onsets_s", 12, 16)):
            _check(errors, field, left[:, p:q], right[:, p:q])
    for i, (lhs, rhs) in enumerate(zip(ra["episodes"], rb["episodes"])):
        fields = sorted(k for k in lhs.keys() | rhs.keys() if k not in lhs or k not in rhs or lhs[k] != rhs[k])
        if fields:
            errors[f"episode_{i}"] = fields
    return errors


def compare_directories(native, replay, partial=False):
    """Check all saved raw data. Never claim incomplete evidence as a pass."""
    base, fast = Path(native).resolve(), Path(replay).resolve()
    old, new = (read_json(root / "manifest.json") for root in (base, fast))
    if base == fast or old.get("engine", "native") != "native" or new.get("engine") not in {"cpp", "cuda"}:
        raise ValueError("Expected distinct native and compiled replay directories, in that order")
    if any(s["mode"] != "isaac" or not s["save_traces"] for s in (old, new)):
        raise ValueError("Two Isaac manifests with saved traces are required")
    if not all(s.get("verify_reset") for s in (old, new)):
        raise ValueError("Use --verify-reset in both runs to audit actual PhysX velocities")
    for field in sorted(old.get("runtime", {}).keys() | new.get("runtime", {}).keys()):
        if old.get("runtime", {}).get(field) != new.get("runtime", {}).get(field):
            raise ValueError(f"Runtime mismatch in {field}")
    for field in ("task", "profile", "seed", "num_envs", "speed", "current", "amplitude", "gain",
                  "seconds", "warmup", "device", "topologies", "grid", "corners", "criteria",
                  "sample_ms", "policy_ms", "ref_period", "ref_phase", "checkpoint_sha256"):
        if old[field] != new[field]:
            raise ValueError(f"Manifest mismatch in {field}")
    rows = []
    initial = None
    planned = [(g, p) for g in old["topologies"] for p in pairs(old)]
    for graph, pair in planned:
        cell = key(graph, pair)
        if partial and not any((d / cell / "result.json").exists() for d in (base, fast)):
            continue
        row = dict(cell=cell)
        try:
            a = _records(base, old, graph, pair)
            b = _records(fast, new, graph, pair)
            if initial is None:
                initial = {k: v for k, v in a[1].items() if k.startswith("initial_")}
            row["errors"] = _compare_records(a, b)
            drift = {}
            for name, anchor in initial.items():
                _check(drift, name, anchor, a[1][name])
            if drift:
                row["errors"]["unpaired_starts"] = drift
            for label, (result, _) in (("reference_s", a), ("replay_s", b)):
                elapsed = float(result["diagnostics"]["elapsed_wall_s"])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("Invalid elapsed time")
                row[label] = elapsed
        except (OSError, KeyError, TypeError, ValueError, IndexError, zipfile.BadZipFile) as exc:
            row["errors"] = {"record": str(exc)}
        row["passed"] = not row["errors"]
        rows.append(row)
    if not rows:
        raise ValueError("No matching committed records")
    passed = all(row["passed"] for row in rows)
    report = dict(passed=passed, cells=rows, planned=len(planned), checked=len(rows),
                  complete=len(rows) == len(planned), mode="isaac")
    if passed:
        report["reference_s"] = sum(row["reference_s"] for row in rows)
        report["replay_s"] = sum(row["replay_s"] for row in rows)
        report["rollout_speedup"] = report["reference_s"] / report["replay_s"]
        report["timing_scope"] = "rollout only, excluding Kit startup and any prior offline plan generation"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    task = p.add_mutually_exclusive_group()
    task.add_argument("--suite", choices=["quick", "smoke"])
    task.add_argument("--compare", type=Path, nargs=2, metavar=("NATIVE", "REPLAY"))
    p.add_argument("--partial", action="store_true", help="Allow cells absent from BOTH runs")
    p.add_argument("--device", default="cuda:0", help="Validate compiled and PyTorch on the same device")
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=50001)
    p.add_argument("--json", type=Path, help="Write machine-readable results")
    args = p.parse_args(argv)
    if args.partial and not args.compare:
        p.error("--partial requires --compare")
    try:
        if args.compare:
            report = compare_directories(*args.compare, partial=args.partial)
        else:
            rows = []
            for graph, pair, frames in cases(args.suite or "quick"):
                print(f"Checking {key(graph, pair)}, {frames} frames", flush=True)
                row = check_case(graph, pair, frames, args.device, args.num_envs, args.seed)
                rows.append(row)
                print("PASS" if row["passed"] else "FAIL", row["cell"], flush=True)
            report = dict(mode="neural", device=args.device, suite=args.suite or "quick",
                          passed=all(row["passed"] for row in rows), cells=rows)
            if report["passed"]:
                # Includes first-call compilation if necessary. No Isaac physics here.
                report["neural_speedup"] = (sum(r["reference_s"] for r in rows) /
                                            sum(r["compiled_s"] for r in rows))
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        report = {"passed": False, "error": str(exc)}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.json, report)
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
