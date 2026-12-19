"""Dynamic loader for the AOT-compiled ``_diffvis_cuda`` PyTorch op library."""

from __future__ import annotations

import sysconfig
from pathlib import Path

import torch

_LOADED = False


def library_path() -> Path:
    """Return the expected path to the compiled ``_diffvis_cuda`` shared library."""
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return Path(__file__).with_name(f"_diffvis_cuda{suffix}")


def is_available() -> bool:
    """Return True when the compiled ``_diffvis_cuda`` extension is present."""
    return library_path().is_file()


def load_ops() -> None:
    """Load ``_diffvis_cuda`` into ``torch.ops.diffvis_cuda`` (idempotent)."""
    global _LOADED
    if _LOADED:
        return
    lib = library_path()
    if not lib.is_file():
        raise RuntimeError(
            f"Compiled CUDA extension not found at {lib}. "
            "Build with `uv sync` (DIFFVIS_BUILD_CUDA=ON)."
        )
    torch.ops.load_library(str(lib))
    _LOADED = True


def build_info() -> str:
    """Return the compiled CUDA toolkit version and target architecture string."""
    load_ops()
    return str(torch.ops.diffvis_cuda.build_info())


def smoke_add_one(x: torch.Tensor) -> torch.Tensor:
    """Run the compiled CUDA smoke kernel returning ``x + 1.0``."""
    load_ops()
    return torch.ops.diffvis_cuda.smoke_add_one(x)
