"""Load project-local CUDA DLLs in the inference worker on Windows."""

import ctypes
import os
import sys
from pathlib import Path


def load_cuda_libraries(*, extra=None, libraries=("cublas64_12.dll", "cudnn64_9.dll")):
    roots = [Path(sys.prefix) / "Lib/site-packages"]
    if extra is not None:
        roots.insert(0, extra)
    directories = [
        str(path) for root in roots for path in (root / "nvidia").glob("*/bin")
    ]
    os.environ["PATH"] = os.pathsep.join(
        dict.fromkeys([*directories, *os.environ["PATH"].split(os.pathsep)])
    )
    handles = [os.add_dll_directory(path) for path in directories]
    try:
        for name in libraries:
            handles.append(ctypes.WinDLL(name, winmode=0))
    except OSError as exc:
        raise RuntimeError(
            f"CUDA could not load {name}. Check the project-local CUDA runtime."
        ) from exc
    return handles
