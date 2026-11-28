"""Loads the stevox CUDA extension. Builds it once with MSVC+nvcc (torch JIT), then imports the
compiled module directly on later launches — no compiler toolchain, no console windows at startup."""
import hashlib
import importlib.util
import os
from functools import lru_cache

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "csrc", "w4a16.cu")


def _ext_name(arch: str) -> str:
    with open(_SRC, "rb") as f:
        digest = hashlib.sha1(f.read()).hexdigest()[:10]
    return f"stevox_kernels_{arch}_{digest}"  # source change -> new name -> rebuild


@lru_cache(maxsize=1)
def ext():
    import torch  # loads CUDA / torch DLLs the extension links against
    from torch.utils.cpp_extension import _get_build_directory

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    name = _ext_name(arch)
    build_dir = _get_build_directory(name, verbose=False)
    for fn in (f"{name}.pyd", f"{name}.so"):
        path = os.path.join(build_dir, fn)
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

    from ._msvc import ensure_msvc
    from torch.utils.cpp_extension import load
    ensure_msvc()
    return load(
        name=name,
        sources=[_SRC],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math", "-lineinfo"],
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        verbose=bool(os.environ.get("STEVOX_VERBOSE_BUILD")),
    )
