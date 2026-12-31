"""Rebuild tables from raw first-episode scores, including unidentified references."""
import csv
import json
from statistics import mean
from pathlib import Path

from modules.hg_eval import Criteria

from .maps import write_maps
from .protocol import METRICS, key, paired_outcome, pairs, resolve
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


def summarize(out: Path, spec):
    absolute, references, rows, details, missing = [], [], [], [], []
    paired = None
    for graph in spec["topologies"]:
        data = {}
        for pair in pairs(spec):
            result = read_cell(make_job(out, spec, graph, pair))
            if result is None:
                missing.append(key(graph, pair))
                continue
            d = result["diagnostics"]
            initial = (d["initial_state_sha256"], d.get("initial_robot_sha256"))
            if paired is not None and paired != initial:
                raise ValueError(f"Unpaired initial states in {key(graph, pair)}. No relative comparison.")
            paired = initial
            data[tuple(pair)] = result
            absolute.append(_absolute(graph, pair, result, spec))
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
    _csv(out / "absolute.csv", absolute)
    _csv(out / "references.csv", references)
    _csv(out / "episodes.csv", details)
    _csv(out / "summary.csv", rows)
    if missing:
        for name in ("map_cells.csv", "map_summary.csv", "maps.svg"):
            (out / name).unlink(missing_ok=True)
        print(f"Partial run. {len(missing)} missing cells. Final maps deferred.")
    else:
        write_maps(rows, out, neural_only=spec["mode"] == "neural")
    status = dict(complete=not missing, finished=len(absolute), missing=missing,
                  grid_complete=len(rows), mode=spec["mode"], profile=spec["profile"],
                  paired_initial_sha256=paired, batch_size=spec["num_envs"])
    write_json(out / "status.json", status)
    print(out / "status.json", flush=True)
    return status
