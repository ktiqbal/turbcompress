from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .codecs import STD_MODE, check_mode, get_codec, has_absolute_bound
from .io import (
    atomic_write_bytes,
    checksum_file,
    pad_ghost_cells,
    read_raw_binary,
    strip_ghost_cells,
    write_raw_binary,
)
from .metadata import FieldMetadata, metadata_path_for


# absolute bound used by the std mode when the field is constant (std = 0)
CONSTANT_FIELD_BOUND = 1e-12


@dataclass(frozen=True)
class ResolvedMode:
    """What a codec is called with for a requested mode, param and field."""

    mode: str
    param: float
    abs_bound: Optional[float] = None  # guaranteed max absolute error, None if the mode has none
    field_std: Optional[float] = None  # std mode only


def resolve_mode(array: np.ndarray, codec: str, mode: str, param: float) -> ResolvedMode:
    """Turn the std mode into the codec's absolute-bound mode; other modes pass through."""
    if mode != STD_MODE:
        return ResolvedMode(mode, param, float(param) if has_absolute_bound(codec, mode) else None)
    check_mode(codec, mode)
    if not (math.isfinite(param) and param > 0):
        raise ValueError(f"std mode needs a finite param (kappa_eps) > 0, got {param}")
    vmin, vmax = array.min(), array.max()
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        raise ValueError("std mode needs a finite field, but it contains NaN or Inf")
    # not std == 0: round-off can give a constant field a tiny non-zero std
    if vmin == vmax:
        std, bound = 0.0, CONSTANT_FIELD_BOUND
    else:
        std = float(array.std(dtype=np.float64))
        bound = float(param) * std
    return ResolvedMode(get_codec(codec).ABSOLUTE_BOUND_MODES[0], bound, bound, std)


def check_decompressed(array: np.ndarray, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Raise unless a decompressed array has the expected shape and dtype."""
    if array.shape != tuple(shape):
        raise ValueError(f"decompressed shape {array.shape} does not match expected {tuple(shape)}")
    if array.dtype != np.dtype(dtype):
        raise ValueError(f"decompressed dtype {array.dtype} does not match expected {dtype}")
    return array


def roundtrip(array: np.ndarray, codec: str, mode: str, param: float) -> tuple[bytes, np.ndarray, ResolvedMode]:
    """Compress and decompress in memory; returns (compressed bytes, reconstruction, resolved mode)."""
    c = get_codec(codec)
    resolved = resolve_mode(array, codec, mode, param)
    compressed = c.compress(array, resolved.mode, resolved.param)
    dtype = str(array.dtype)
    rec = check_decompressed(c.decompress(compressed, array.shape, dtype), array.shape, dtype)
    return compressed, rec, resolved


def decompress_bytes(data: bytes, meta: FieldMetadata) -> np.ndarray:
    array = get_codec(meta.codec).decompress(data, meta.shape, meta.dtype)
    return check_decompressed(array, meta.shape, meta.dtype)


def _ghost_for(ghost: tuple[int, ...], ndim: int) -> tuple[int, ...]:
    return tuple(ghost[i] if i < len(ghost) else 0 for i in range(ndim))


def read_field(
    path: str,
    shape: tuple[int, ...],
    dtype: str,
    order: str = "F",
    ghost: tuple[int, ...] = (0, 0, 0),
) -> np.ndarray:
    """Read a raw field and strip ghost cells (the array a codec actually sees)."""
    array = read_raw_binary(path, shape, dtype, order)
    if any(g > 0 for g in ghost):
        array = strip_ghost_cells(array, _ghost_for(ghost, array.ndim))
    return array


def compress_array(
    array: np.ndarray,
    out_path: str,
    codec: str,
    mode: str,
    param: float,
    *,
    order: str = "F",
    source_checksum: str | None = None,
    source_path: str | None = None,
    ghost_cells: tuple[int, int, int] = (0, 0, 0),
    notes: str | None = None,
) -> FieldMetadata:
    """Compress an in-memory array to out_path and write its sidecar."""
    c = get_codec(codec)
    resolved = resolve_mode(array, codec, mode, param)
    compressed = c.compress(array, resolved.mode, resolved.param)
    if resolved.field_std == 0:
        remark = f"constant field (std = 0): used absolute bound {CONSTANT_FIELD_BOUND:g}"
        notes = f"{notes}; {remark}" if notes else remark

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    atomic_write_bytes(out_path, compressed)

    meta = FieldMetadata(
        shape=array.shape,
        dtype=str(array.dtype),
        codec=codec,
        mode=mode,
        param=param,
        codec_version=c.version(),
        order=order,
        source_checksum=source_checksum,
        source_path=source_path,
        ghost_cells=ghost_cells,
        notes=notes,
        abs_bound=resolved.abs_bound,
        field_std=resolved.field_std,
    )
    meta.to_json(metadata_path_for(out_path))
    return meta


def compress_file(
    in_path: str,
    out_path: str,
    shape: tuple[int, ...],
    dtype: str,
    codec: str,
    mode: str,
    param: float,
    order: str = "F",
    ghost: tuple[int, ...] = (0, 0, 0),
) -> FieldMetadata:
    get_codec(codec)
    checksum = checksum_file(in_path)
    array = read_field(in_path, shape, dtype, order, ghost)
    return compress_array(
        array, out_path, codec, mode, param,
        order=order,
        source_checksum=checksum,
        source_path=os.path.abspath(in_path),
        ghost_cells=tuple(_ghost_for(ghost, 3)),
    )


def decompress_file(
    in_path: str,
    out_path: str,
    meta: FieldMetadata | None = None,
    restore_ghost: bool = False,
) -> None:
    if meta is None:
        meta = FieldMetadata.from_json(metadata_path_for(in_path))

    with open(in_path, "rb") as f:
        array = decompress_bytes(f.read(), meta)

    if restore_ghost and any(g > 0 for g in meta.ghost_cells):
        array = pad_ghost_cells(array, _ghost_for(meta.ghost_cells, array.ndim))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    write_raw_binary(out_path, array, meta.order)
