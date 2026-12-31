"""Atomic records. A trace without a corresponding result is never a completed cell."""
import hashlib
import json
from pathlib import Path
import time

from .protocol import digest, key


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signature(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_job(folder, spec, graph, pair):
    return {**spec, "folder": str(folder / key(graph, pair)), "topology": graph, "pair_ms": pair,
            "signature": signature(spec)}


def read_cell(job):
    path = Path(job["folder"]) / "result.json"
    if not path.exists():
        return None
    data = read_json(path)
    if (any(data[k] != job[k] for k in ("signature", "topology", "pair_ms"))
            or len(data["episodes"]) != job["num_envs"]):
        raise ValueError(f"Result does not match the plan: {path}")
    if job["save_traces"]:
        trace = path.with_name("trace.npz")
        if not trace.exists() or trace.stat().st_size != data["trace_bytes"]:
            raise ValueError(f"Missing/truncated trace: {trace}. Move this cell directory aside and resume.")
    return data


def write_cell(job, result):
    folder = Path(job["folder"])
    data = dict(result, **{k: job[k] for k in ("signature", "topology", "pair_ms")})
    if job["save_traces"]:
        trace = folder / "trace.npz"
        data["trace_bytes"] = trace.stat().st_size
        data["trace_sha256"] = digest(trace)
    if len(data["episodes"]) != job["num_envs"]:
        raise ValueError("Incomplete batch")
    write_json(folder / "result.json", data)
    episodes = data["episodes"]
    print(f"{time.strftime('%H:%M:%S')} {key(job['topology'], job['pair_ms'])}  "
          f"regular={sum(e['rhythm']['ok'] is True for e in episodes)}  "
          f"falls={sum(e['ending'] == 'fall' for e in episodes)}/{len(episodes)}", flush=True)
