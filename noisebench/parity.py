"""Reproduce the N1 trajectory comparison on one device, including time-varying input."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from . import theory


@contextmanager
def host_kernel(engine):
    """Use the exact upstream C++ source. A Windows DLL must unload before cleanup."""
    if sys.platform != "win32" or engine != "cpp":
        yield
        return
    import _ctypes
    from intels00.fast import _launcher
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        raise RuntimeError("MinGW g++ is required for CPU parity on Windows")
    with tempfile.TemporaryDirectory() as dst, os.add_dll_directory(str(Path(compiler).parent)):
        lib = Path(dst) / "host.dll"
        subprocess.run([compiler, "-std=c++17", "-x", "c++", "-O3", "-DIZH_TORCH_LUT=1",
                        "-ffp-contract=off", "-fno-fast-math", "-fopenmp", "-shared",
                        str(_launcher.SOURCE), "-o", str(lib)], check=True)
        dll = ctypes.CDLL(str(lib))
        def symbol(name):
            fn = getattr(dll, name)
            fn.argtypes, fn.restype = _launcher._ABIS[name], None
            return fn
        try:
            with patch.object(_launcher, "_cpu", symbol):
                yield
        finally:
            _ctypes.FreeLibrary(dll._handle)


def compare(engine, samples):
    import torch
    errors, labels = theory.design(samples)
    device = "cuda:0" if engine == "cuda" else "cpu"
    def compute(mode):
        trace, initial, applied = theory.simulate(errors, mode, native_device=device)
        shifts, periods = theory.score(trace)
        kernel, _ = theory.response(applied, labels, shifts, periods)
        return dict(onset=trace, initial=initial, applied=applied, shifts=shifts, periods=periods, kernel=kernel)
    native = compute("native")
    with host_kernel(engine):
        fast = compute(engine)
    failed = [k for k in native if native[k].tobytes() != fast[k].tobytes()]
    if failed:
        raise RuntimeError(f"Native and {engine} differ in {failed}. Do not start a campaign.")
    if not np.isfinite(native["kernel"]).all():
        raise RuntimeError("Unresolved impulse events")
    return dict(engine=engine, device=device, torch=str(torch.__version__), trials=len(labels),
                onset_entries=int(native["onset"].size), bitwise_equal=list(native),
                matched=int(np.isfinite(native["shifts"]).all(axis=1).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("cpp", "cuda"), default="cpp")
    p.add_argument("--samples", type=int, default=16)
    args = p.parse_args()
    print(json.dumps(compare(args.engine, args.samples), indent=2))
