from __future__ import annotations

import os

import numpy as np
import zfpy

from .io import (
    atomic_write_bytes,
    checksum_file,
    read_raw_binary,
    strip_ghost_cells,
    write_raw_binary,
)
from .metadata import FieldMetadata, ZfpMode, metadata_path_for

# zfpy 1.0.1 does not support a reversible kwarg in compress_numpy.
# We raise early rather than silently falling back to a lossy mode.
_REVERSIBLE_SUPPORTED = False


def compress_array(
    array: np.ndarray,
    mode: ZfpMode,
    param: float | int,
) -> bytes:
    if mode == "fixed_rate":
        return zfpy.compress_numpy(array, rate=float(param))
    if mode == "fixed_precision":
        return zfpy.compress_numpy(array, precision=int(param))
    if mode == "fixed_accuracy":
        return zfpy.compress_numpy(array, tolerance=float(param))
    if mode == "reversible":
        raise NotImplementedError(
            "zfpy 1.0.1 does not expose a reversible mode via compress_numpy. "
            "Upgrade to a zfpy build that supports it, or use fixed_accuracy with "
            "a very tight tolerance instead."
        )
    raise ValueError(f"Unknown zfp mode: {mode!r}")


def decompress_array(
    data: bytes,
    shape: tuple[int, ...],
    dtype: str,
) -> np.ndarray:
    # zfpy.decompress_numpy recovers shape/dtype from the header written by
    # compress_numpy (write_header=True by default).
    arr = zfpy.decompress_numpy(data)
    if arr.shape != tuple(shape):
        raise ValueError(
            f"Decompressed shape {arr.shape} does not match expected {shape}"
        )
    if arr.dtype != np.dtype(dtype):
        raise ValueError(
            f"Decompressed dtype {arr.dtype} does not match expected {dtype}"
        )
    return arr


def compress_file(
    in_path: str,
    out_path: str,
    shape: tuple[int, ...],
    dtype: str,
    mode: ZfpMode,
    param: float | int,
    order: str = "C",
    ghost: tuple[int, ...] = (0, 0, 0),
) -> FieldMetadata:
    checksum = checksum_file(in_path)
    array = read_raw_binary(in_path, shape, dtype, order)

    if any(g > 0 for g in ghost):
        # ghost tuple must be padded/truncated to match array ndim
        g = tuple(ghost[i] if i < len(ghost) else 0 for i in range(array.ndim))
        array = strip_ghost_cells(array, g)

    compressed = compress_array(array, mode, param)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    atomic_write_bytes(out_path, compressed)

    meta = FieldMetadata(
        shape=array.shape,
        dtype=dtype,
        order=order,
        zfp_mode=mode,
        zfp_param=param,
        source_checksum=checksum,
        source_path=os.path.abspath(in_path),
        ghost_cells=ghost if len(ghost) == 3 else (ghost + (0, 0, 0))[:3],
    )
    meta.to_json(metadata_path_for(out_path))
    return meta


def decompress_file(
    in_path: str,
    out_path: str,
    meta: FieldMetadata | None = None,
    restore_ghost: bool = False,
) -> None:
    if meta is None:
        meta = FieldMetadata.from_json(metadata_path_for(in_path))

    with open(in_path, "rb") as f:
        data = f.read()

    array = decompress_array(data, meta.shape, meta.dtype)

    if restore_ghost and any(g > 0 for g in meta.ghost_cells):
        array = _pad_ghost(array, meta.ghost_cells)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    write_raw_binary(out_path, array, meta.order)


def _pad_ghost(array: np.ndarray, ghost: tuple[int, ...]) -> np.ndarray:
    from .io import pad_ghost_cells
    g = tuple(ghost[i] if i < array.ndim else 0 for i in range(array.ndim))
    return pad_ghost_cells(array, g)
