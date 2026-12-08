from __future__ import annotations

from importlib.metadata import version as _dist_version

import numpy as np
import pysz

MODES = ("abs", "rel", "psnr", "l2norm")
DEFAULT_MODE = "abs"
ABSOLUTE_BOUND_MODES = ("abs",)

_BOUNDS = {
    "abs": (pysz.szErrorBoundMode.ABS, "absErrorBound"),
    "rel": (pysz.szErrorBoundMode.REL, "relErrorBound"),
    "psnr": (pysz.szErrorBoundMode.PSNR, "psnrErrorBound"),
    "l2norm": (pysz.szErrorBoundMode.L2NORM, "l2normErrorBound"),
}


def compress(array: np.ndarray, mode: str, param: float) -> bytes:
    if mode not in _BOUNDS:
        raise ValueError(f"unknown sz3 mode {mode!r}; choose from {', '.join(MODES)}")
    eb_mode, attr = _BOUNDS[mode]
    cfg = pysz.szConfig(*array.shape)
    cfg.errorBoundMode = eb_mode
    setattr(cfg, attr, float(param))
    compressed, _ = pysz.sz.compress(array, cfg)
    return bytes(compressed)


def decompress(data: bytes, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    array, cfg = pysz.sz.decompress(np.frombuffer(data, dtype=np.uint8), np.dtype(dtype), tuple(shape))
    # pysz reshapes to whatever shape it is given; the stream header holds the real one
    if tuple(cfg.dims) != tuple(shape):
        raise ValueError(f"sz3 stream has shape {tuple(cfg.dims)}, sidecar says {tuple(shape)}")
    return array


def version() -> str:
    return _dist_version("pysz")


def error_grows_with_param(mode: str) -> bool:
    return mode != "psnr"
