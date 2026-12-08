from __future__ import annotations

from importlib.metadata import version as _dist_version

import numpy as np
import zfpy

MODES = ("fixed_accuracy", "fixed_rate", "fixed_precision")
DEFAULT_MODE = "fixed_accuracy"
ABSOLUTE_BOUND_MODES = ("fixed_accuracy",)


def compress(array: np.ndarray, mode: str, param: float) -> bytes:
    if mode == "fixed_accuracy":
        return zfpy.compress_numpy(array, tolerance=float(param))
    if mode == "fixed_rate":
        return zfpy.compress_numpy(array, rate=float(param))
    if mode == "fixed_precision":
        return zfpy.compress_numpy(array, precision=int(param))
    if mode == "reversible":
        # zfpy 1.0.1 has no reversible kwarg; never fall back to a lossy mode
        raise NotImplementedError(
            "zfpy 1.0.1 does not expose a reversible mode via compress_numpy; "
            "use fixed_accuracy with a very tight tolerance instead"
        )
    raise ValueError(f"unknown zfp mode {mode!r}; choose from {', '.join(MODES)}")


def decompress(data: bytes, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    # shape and dtype come from the zfp header that compress_numpy writes
    return zfpy.decompress_numpy(data)


def version() -> str:
    return _dist_version("zfpy")


def error_grows_with_param(mode: str) -> bool:
    return mode == "fixed_accuracy"
