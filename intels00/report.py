"""Rebuild tables from raw first-episode scores, including unidentified references."""
import csv
import hashlib
import json
from collections import Counter
from statistics import mean
from pathlib import Path

import numpy as np

from modules.hg_eval import Criteria

from .maps import write_maps
from .protocol import METRICS, digest, key, paired_outcome, pairs, resolve
from .storage import make_job, read_cell, write_json


def _csv(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _metrics(ep):
    # The paper evaluates relative rhythm, including synchronous rhythms.
    # ep["cpg"] is the *separate* repository test for desired diagonals.
    return {"cpg": ep["rhythm"], "gait": ep["gait"]}


def _average(values):
    data = [v for v in values if v is not None]
    return mean(data) if data else None


def _absolute(graph, xy, data, spec):
    episodes = data["episodes"]

    def reasons(metric):
        counts = Counter(e[metric]["reason"] for e in episodes)
        return " ".join(f"{key}={counts[key]}" for key in sorted(counts))

    return dict(
        topology=graph, h_ms=xy[0], g_ms=xy[1], role="grid" if xy in spec["grid"] else "reference",
        wall_s=data["diagnostics"].get("elapsed_wall_s"),
        n=len(episodes), regular=sum(e["rhythm"]["ok"] is True for e in episodes),
        target_diagonals=sum(e["cpg"]["ok"] is True for e in episodes),
        gait_ok=sum(e["gait"]["ok"] is True for e in episodes) if spec["mode"] == "isaac" else None,
        falls=sum(e["ending"] == "fall" for e in episodes) if spec["mode"] == "isaac" else None,
        early_timeout=sum(e["ending"] == "early_timeout" for e in episodes) if spec["mode"] == "isaac" else None,
        mean_vx=_average(e.get("mean_vx") for e in episodes),
        mean_speed_rmse=_average(e["gait"].get("speed_rmse_m_s") for e in episodes),
        mean_standing_fraction=_average(e.get("standing_fraction") for e in episodes),
        mean_readout_fraction=_average(e["cpg"].get("readout_fraction") for e in episodes),
        integration_steps_mean=_average(e.get("steps", data["diagnostics"].get("integration_steps")) for e in episodes),
        deliveries_mean=_average(e.get("deliveries", data["diagnostics"].get("deliveries")) for e in episodes),
        rhythm_reasons=reasons("rhythm"),
        gait_reasons=reasons("gait") if spec["mode"] == "isaac" else None,
        reset_stale_envs=data["diagnostics"].get("reset_stale_envs"),
        **{f"touchdowns_{leg}_total": sum(e["touchdowns"][idx] for e in episodes)
           if all("touchdowns" in e for e in episodes) else None
           for idx, leg in enumerate(("fl", "fr", "rl", "rr"))},
    )


def _references(data, graph, spec, records):
    result = []
    for i in range(spec["num_envs"]):
        levels = [[_metrics(data[tuple(xy)]["episodes"][i]) for xy in group] for group in spec["corners"]]
        refs = {m: resolve(levels, m, spec) for m in METRICS}
        result.append(refs)
        for m, (level, anchor, history) in refs.items():
            xy = [None, None] if level is None else spec["corners"][level][0]
            records.append(dict(
                topology=graph, replicate=i, metric=m, resolved=int(level is not None), level=level,
                h_ms=xy[0], g_ms=xy[1], first_anchor_reason=levels[0][0][m]["reason"],
                period_s=json.dumps(anchor["period_s"]) if anchor else "",
                phase_cycles=json.dumps(anchor["phase_cycles"]) if anchor else "",
                checks=json.dumps(history, allow_nan=False, separators=(",", ":")),
            ))
    return result


def _score_cell(graph, xy, data, refs, spec, details):
    criteria = Criteria(**spec["criteria"])
    row = dict(topology=graph, h_ms=xy[0], g_ms=xy[1], n=len(refs))
    counts = {m: [0, 0] for m in (*METRICS, "joint")}
    for i, episode in enumerate(data["episodes"]):
        verdict = paired_outcome(_metrics(episode), refs[i], criteria)
        if spec["mode"] == "neural":
            verdict["joint"]["ok"] = None
        record = dict(topology=graph, h_ms=xy[0], g_ms=xy[1], replicate=i, ending=episode["ending"],
                      regular=episode["rhythm"]["ok"], diagonal_readout=episode["cpg"]["ok"],
                      gait_absolute=episode["gait"]["ok"], gait_absolute_reason=episode["gait"]["reason"],
                      speed_rmse_m_s=episode["gait"].get("speed_rmse_m_s"), mean_vx=episode.get("mean_vx"),
                      standing_fraction=episode.get("standing_fraction"))
        for name, metric in _metrics(episode).items():
            for field in ("period_s", "phase_cycles", "cv", "phase_order"):
                for leg, x in zip(("fl", "fr", "rl", "rr"), metric.get(field, [None]*4)):
                    record[f"{name}_{field}_{leg}"] = x
        for m, value in verdict.items():
            ok = value["ok"]
            counts[m][0] += int(ok is True)
            counts[m][1] += int(ok is None)
            record[m] = "unknown" if ok is None else "pass" if ok else "fail"
            if m in METRICS:
                for k in ("reason", "refinement", "period_error", "phase_error"):
                    record[m + "_" + k] = value.get(k)
        details.append(record)
    for m, (passed, unknown) in counts.items():
        row[m + "_pass"] = passed
        row[m + "_unknown"] = unknown
        row[m + "_fail"] = len(refs)-passed-unknown
    return row


# Keep the original order used by rollout(). Do not round or alter any saved data.
_NEURON = {"v": 8, "u": 8}
_ROBOT = {"root_pos_w": 3, "root_quat_w": 4, "root_lin_vel_b": 3, "root_ang_vel_b": 3,
          "joint_pos": 12, "joint_vel": 12}


def _initial_hashes(data):
    d = data["diagnostics"]
    return d.get("initial_state_sha256"), d.get("initial_robot_sha256")


def _load_initial(folder, data, spec):
    """Read only initial fields, checking both the original file and state hashes."""
    trace = folder / "trace.npz"
    if digest(trace) != data.get("trace_sha256"):
        raise ValueError(f"Trace checksum mismatch: {trace}")
    groups = [_NEURON, _ROBOT] if spec["mode"] == "isaac" else [_NEURON]
    arrays = {}
    with np.load(trace, allow_pickle=False) as archive:
        for fields, expected in zip(groups, _initial_hashes(data)):
            sha = hashlib.sha256()
            for field, width in fields.items():
                name = "initial_" + field
                if name not in archive:
                    raise ValueError(f"Missing {name} in {trace}")
                a = archive[name]
                if (a.shape != (spec["num_envs"], width) or a.dtype.kind != "f"
                        or not np.isfinite(a).all()):
                    raise ValueError(f"Invalid {name} in {trace}")
                if field == "root_quat_w" and np.any(~np.any(a != 0, axis=1)):
                    raise ValueError(f"Zero quaternion in {trace}")
                arrays[field] = a
                sha.update(a.tobytes())
            if expected and sha.hexdigest() != expected:
                raise ValueError(f"Initial state checksum mismatch in {trace}: {list(fields)}")
    return arrays


def _pair_rows(out, spec, starts):
    """Preserve the hash fast path. Resolve only exact representation equivalences."""
    if not starts:
        return []
    anchor, base = starts[0]
    reference = None
    rows = []
    for cell, data in starts:
        for i, group in enumerate(("neural", "robot")):
            if group == "robot" and spec["mode"] != "isaac":
                continue
            original, current = _initial_hashes(base)[i], _initial_hashes(data)[i]
            row = dict(cell=cell, anchor=anchor, group=group, reference_hash=original,
                       cell_hash=current, field="", status="", env_count=0, max_abs_delta=None,
                       env_index=None, component=None, reference_value=None, cell_value=None)
            if not original or not current:
                rows.append(dict(row, status="missing_hash"))
            elif original == current:
                rows.append(dict(row, status="identical"))
            elif not spec["save_traces"]:
                rows.append(dict(row, status="unverified_no_trace"))
        # Compare all affected fields in a single read.
        if _initial_hashes(base) == _initial_hashes(data) or not spec["save_traces"]:
            continue
        if reference is None:
            reference = _load_initial(out / anchor, base, spec)
        candidate = _load_initial(out / cell, data, spec)
        for field, a in reference.items():
            b = candidate[field]
            if a.dtype == b.dtype and a.tobytes() == b.tobytes():
                continue
            i = int(field in _ROBOT)
            item = dict(cell=cell, anchor=anchor, group=("neural", "robot")[i],
                        reference_hash=_initial_hashes(base)[i], cell_hash=_initial_hashes(data)[i],
                        field="initial_" + field)
            # q and -q encode exactly the same rotation. Flip entire quaternion
            # rows, never individual components. Keep the unmodified raw trace.
            flip = np.zeros(len(a), dtype=bool)
            if field == "root_quat_w":
                flip = np.all(a == -b, axis=1)
            aligned = np.where(flip[:, None], -b, b)
            delta = np.abs(a.astype(np.float64) - aligned.astype(np.float64))
            changed = np.any(a != aligned, axis=1)
            if a.dtype != b.dtype:
                status = "dtype_mismatch"
            elif changed.any():
                status = "mismatch"
            elif flip.any():
                status = "equivalent_quaternion"
            else:
                status = "signed_zero"
            raw_change = (a != b) | (np.signbit(a) != np.signbit(b))
            affected = changed if status == "mismatch" else raw_change.any(axis=1)
            if status == "dtype_mismatch":
                affected[:] = True
            index = delta.argmax() if changed.any() else raw_change.argmax()
            env, j = np.unravel_index(index, delta.shape)
            rows.append(dict(item, status=status, env_count=int(affected.sum()),
                             max_abs_delta=float(delta.max()), env_index=int(env), component=int(j),
                             reference_value=float(a[env, j]), cell_value=float(b[env, j])))
    return rows


def summarize(out: Path, spec):
    absolute, references, rows, details, missing, starts = [], [], [], [], [], []
    for graph in spec["topologies"]:
        for pair in pairs(spec):
            result = read_cell(make_job(out, spec, graph, pair))
            name = key(graph, pair)
            if result is None:
                missing.append(name)
                continue
            absolute.append(_absolute(graph, pair, result, spec))
            # Do not keep full episode lists in memory across topologies.
            starts.append((name, {"diagnostics": result["diagnostics"],
                                  "trace_sha256": result.get("trace_sha256")}))
    _csv(out / "absolute.csv", absolute)
    audit = _pair_rows(out, spec, starts)
    _csv(out / "pairing.csv", audit)
    allowed = {"identical", "signed_zero", "equivalent_quaternion"}
    blocked = [r for r in audit if r["status"] not in allowed]
    status = dict(complete=False, finished=len(absolute), missing=missing, grid_complete=0,
                  mode=spec["mode"], profile=spec["profile"], batch_size=spec["num_envs"],
                  pairing_ok=bool(starts) and not blocked,
                  acquisition_complete=not missing, pairing_issues=len(blocked),
                  pairing_anchor=starts[0][0] if starts else None)
    if blocked:
        # Never leave stale relative products in a directory that failed pairing.
        for filename in ("references.csv", "episodes.csv", "summary.csv", "map_cells.csv",
                         "map_summary.csv", "maps.svg"):
            (out / filename).unlink(missing_ok=True)
        write_json(out / "status.json", status)
        for r in blocked[:12]:
            print(f"{r['cell']}: {r['group']} {r['field']} {r['status']} "
                  f"max_abs_delta={r['max_abs_delta']} env={r['env_index']} component={r['component']}",
                  flush=True)
        raise ValueError(f"Unpaired initial states in {blocked[0]['cell']}. No relative comparison. "
                         f"See {out / 'pairing.csv'} and {out / 'absolute.csv'}.")
    equivalent = [r for r in audit if r["status"] != "identical"]
    if equivalent:
        print(f"Verified {len(equivalent)} equivalent fields (signed zero / quaternion sign). See pairing.csv.")
    if len(starts) >= 2:
        print(f"[INTELS] Paired starts verified for {len(starts)} cells. See pairing.csv.", flush=True)
    for graph in spec["topologies"]:
        data = {}
        for pair in pairs(spec):
            result = read_cell(make_job(out, spec, graph, pair))
            if result is not None:
                data[tuple(pair)] = result
        if not all(tuple(p) in data for group in spec["corners"] for p in group):
            continue
        refs = _references(data, graph, spec, references)
        for m in METRICS:
            if m == "gait" and spec["mode"] == "neural":
                continue
            n_ok = sum(r[m][0] is not None for r in refs)
            print(f"{graph}: {m} resolved references {n_ok}/{len(refs)}", flush=True)
        for xy in spec["grid"]:
            if tuple(xy) in data:
                rows.append(_score_cell(graph, xy, data[tuple(xy)], refs, spec, details))
    _csv(out / "references.csv", references)
    _csv(out / "episodes.csv", details)
    _csv(out / "summary.csv", rows)
    if missing:
        for name in ("map_cells.csv", "map_summary.csv", "maps.svg"):
            (out / name).unlink(missing_ok=True)
        print(f"Partial run. {len(missing)} missing cells. Final maps deferred.")
    else:
        write_maps(rows, out, neural_only=spec["mode"] == "neural")
    status.update(complete=not missing, grid_complete=len(rows),
                  paired_initial_sha256=_initial_hashes(starts[0][1]) if starts and not equivalent else None,
                  equivalent_fields=len(equivalent))
    write_json(out / "status.json", status)
    print(out / "status.json", flush=True)
    return status
