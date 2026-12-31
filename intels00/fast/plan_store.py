"""Optional portable, integrity-checked, non-pickle cache of motor-facing plans."""
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .precompute_cpg import Plan, _check
from ..protocol import digest

def _path(cpg, frames, engine, root):
    dims = _check(cpg, frames, engine)
    core = cpg._izh
    device = core.v.device
    params = [2, engine, dims, cpg.clock.quantum_s, str(torch.__version__),
              torch.get_float32_matmul_precision(), str(device), torch.version.cuda]
    if device.type == "cuda":
        params.extend([torch.cuda.get_device_name(device), torch.backends.cuda.matmul.allow_tf32])
    sha = hashlib.sha256(json.dumps(params, allow_nan=False).encode())
    for name in ("izh_cuda.cu", "precompute_cpg.py", "_launcher.py"):
        sha.update(Path(__file__).with_name(name).read_bytes())
    for arr in (core.v, core.u, core.current, core.weights, cpg._r, cpg._r_dot, cpg._mu):
        sha.update(arr.detach().cpu().contiguous().numpy().tobytes())
    return Path(root) / (sha.hexdigest() + ".npz")


def save_plan(cpg, frames, engine, root, plan):
    path = _path(cpg, frames, engine, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f.name: getattr(plan, f.name).cpu().numpy() for f in fields(Plan)}
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / path.name
        np.savez(f, **arrays, fingerprint=path.stem)
        checksum = digest(f)
        f.with_suffix(".sha256").write_text(checksum + "\n")
        f.replace(path)
        f.with_suffix(".sha256").replace(path.with_suffix(".sha256"))
    return {"plan_file": path.name, "plan_sha256": checksum}


@torch.inference_mode()
def load_plan(cpg, frames, engine, root):
    path = _path(cpg, frames, engine, root)
    if not path.is_file() or not path.with_suffix(".sha256").is_file():
        raise ValueError(f"No matching plan: {path}. Check clock, batch, engine, device, seed and latched actions.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != path.with_suffix(".sha256").read_text().strip():
            raise ValueError(f"Corrupt plan: {path}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            if str(arrays["fingerprint"]) != path.stem:
                raise ValueError(f"Mismatched plan: {path}")
            result = Plan(**{f.name: torch.from_numpy(arrays[f.name]).to(cpg._r.device) for f in fields(Plan)})
    return result
