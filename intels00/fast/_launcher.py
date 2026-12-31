"""Linux launchers. PyTorch owns memory, CUDA context, device selection and stream."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).with_name("izh_cuda.cu")
I, L, P, S, U, Z = C.c_int, C.c_longlong, C.c_void_p, C.c_char_p, C.c_uint, C.c_size_t
ABI = (I, I, L, L, L, L, P, P, P, P, P, P)
# n, substeps, delivery stride, then 17 tensor pointers for a live frame.
_ABIS = {"izh_run": ABI, "izh_step": (I, I, I) + (P,) * 17}


@lru_cache(maxsize=2)
def _cpu(symbol="izh_run"):
    # Build once per process, not in the repository or a shared writable cache.
    with tempfile.TemporaryDirectory(prefix="izh_intels_") as folder:
        so = Path(folder) / "host.so"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-x", "c++", "-O3",
                        "-DIZH_TORCH_LUT=1", "-ffp-contract=off", "-fno-fast-math", "-fopenmp", "-shared",
                        "-fPIC", str(SOURCE), "-o", str(so)], check=True)
        run = getattr(C.CDLL(str(so)), symbol)
        run.argtypes, run.restype = _ABIS[symbol], None
        return run


def _nvrtc(arch):
    attempts = []
    candidates = ["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"]
    for folder in sys.path:
        if folder and Path(folder).is_absolute():
            for sub in ("nvidia/cuda_nvrtc/lib", "nvidia/cu13/lib", "torch/lib"):
                candidates.extend(sorted((Path(folder) / sub).glob("libnvrtc.so.*")))
    for name in candidates:
        try:
            lib = C.CDLL(str(name))
            n = I()
            if lib.nvrtcGetNumSupportedArchs(C.byref(n)) == 0:
                supported = (I * n.value)()
                if lib.nvrtcGetSupportedArchs(supported) == 0 and arch in supported:
                    return lib
            attempts.append(f"{name} cannot compile sm_{arch}")
        except (OSError, AttributeError) as exc:
            attempts.append(str(exc))
    raise RuntimeError("Cannot load NVIDIA NVRTC from the CUDA/PyTorch installation. "
                       + " | ".join(attempts[:3]))


@lru_cache(maxsize=8)
def compile_cuda(arch):
    """Compile the real kernel to native CUBIN, also possible on a host without a GPU."""
    compiler = _nvrtc(arch)
    def check(code):
        if code:
            compiler.nvrtcGetErrorString.restype = S
            raise RuntimeError("NVRTC: " + compiler.nvrtcGetErrorString(code).decode())

    opts = [b"--std=c++17", b"-DIZH_TORCH_LUT=1", f"--gpu-architecture=sm_{int(arch)}".encode(),
            b"--fmad=false", b"--ftz=false", b"--prec-div=true", b"--prec-sqrt=true"]
    program = P()
    check(compiler.nvrtcCreateProgram(C.byref(program), SOURCE.read_bytes(), b"izh_cuda.cu", 0, None, None))
    try:
        rc = compiler.nvrtcCompileProgram(program, len(opts), (S * len(opts))(*opts))
        size = Z()
        if rc:
            check(compiler.nvrtcGetProgramLogSize(program, C.byref(size)))
            log = C.create_string_buffer(size.value)
            check(compiler.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"CUDA compilation failed for sm_{arch}. "
                               "Use NVRTC supporting this architecture. " + log.value.decode())
        check(compiler.nvrtcGetCUBINSize(program, C.byref(size)))
        image = C.create_string_buffer(size.value)
        check(compiler.nvrtcGetCUBIN(program, image))
        return image.raw
    finally:
        compiler.nvrtcDestroyProgram(C.byref(program))


@lru_cache(maxsize=1)
def _driver():
    drv = C.CDLL("libcuda.so.1")
    for name, signature in {
        "cuCtxGetCurrent": [C.POINTER(P)],
        "cuModuleLoadData": [C.POINTER(P), P],
        "cuModuleGetFunction": [C.POINTER(P), P, S],
        "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, C.POINTER(P), C.POINTER(P)],
        "cuGetErrorString": [I, C.POINTER(S)]
    }.items():
        func = getattr(drv, name)
        func.argtypes, func.restype = signature, I
    return drv


def _check(code):
    if code:
        error = S()
        _driver().cuGetErrorString(code, C.byref(error))
        raise RuntimeError(f"CUDA driver error {code}: {error.value!r}")


@lru_cache(maxsize=None)
def _load(arch, context, symbol):
    # The driver owns the loaded module until destruction of its context.
    module, fn = P(), P()
    _check(_driver().cuModuleLoadData(C.byref(module), compile_cuda(arch)))
    _check(_driver().cuModuleGetFunction(C.byref(fn), module, symbol.encode()))
    return fn


def _function(device, symbol="izh_run"):
    import torch
    major, minor = torch.cuda.get_device_capability(device)
    ctx = P()
    _check(_driver().cuCtxGetCurrent(C.byref(ctx)))
    if not ctx.value:
        raise RuntimeError("PyTorch has no current CUDA context")
    return _load(10 * major + minor, ctx.value, symbol)


def warmup(engine, device):
    import torch
    device = torch.device(device)
    if engine == "cpp" and device.type == "cpu":
        _cpu()
    elif engine == "cuda" and device.type == "cuda":
        with torch.cuda.device(device):
            torch.empty(1, device=device)
            _function(device)
    else:
        raise ValueError(f"{engine} cannot run on {device}. Use cpp on cpu or cuda on cuda:0.")


def launch(engine, sizes, tensors, *, symbol="izh_run"):
    import torch
    args = (*sizes, *(x.data_ptr() for x in tensors))
    abi = _ABIS[symbol]
    if len(args) != len(abi):
        raise ValueError(f"Bad argument count for {symbol}")
    if engine == "cpp":
        _cpu(symbol)(*args)
        return
    device = tensors[0].device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        kernel = _function(device, symbol)
        values = [tp(v) for tp, v in zip(abi, args, strict=True)]
        pointers = (P * len(values))(*(C.addressof(v) for v in values))
        # One warp per block distributes small batches across more SMs.
        _check(_driver().cuLaunchKernel(kernel, (sizes[0]+3)//4, 1, 1, 32, 1, 1,
                                        0, stream.cuda_stream, pointers, None))
        for tensor in tensors:
            tensor.record_stream(stream)
