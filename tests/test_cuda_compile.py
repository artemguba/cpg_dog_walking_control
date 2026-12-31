"""Offline compilation and host checks. No CUDA device is used in this file."""
from pathlib import Path
import shutil
import subprocess

import pytest

from intels00.fast._launcher import _nvrtc, compile_cuda


@pytest.mark.parametrize("arch", [80, 120])
def test_nvrtc_cubin_without_cuda_driver(arch):
    try:
        _nvrtc(arch)
    except RuntimeError as err:
        pytest.skip(str(err))
    image = compile_cuda(arch)
    assert image.startswith(b"\x7fELF") and b"izh_run" in image and b"izh_step" in image


@pytest.mark.parametrize("lookup", [0, 1])
def test_cuda_branch_as_cooperative_threads(tmp_path, lookup):
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("This diagnostic needs a C++20 compiler")
    probe = subprocess.run(
        [cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", "-"], text=True,
        input="#include <barrier>\n#include <thread>\nstd::barrier<> b(8); std::jthread t;\n",
        capture_output=True,
    )
    if probe.returncode:
        pytest.skip("C++20 thread barriers are not available")
    binary = tmp_path / "warp_host"
    source = Path(__file__).with_name("warp_host.cpp")
    subprocess.run([cxx, "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-pthread", f"-DIZH_TORCH_LUT={lookup}", str(source), "-o", str(binary)],
                   check=True)
    # A missing partner at a barrier must fail the test, not hang the suite.
    subprocess.run([str(binary)], check=True, timeout=30)
