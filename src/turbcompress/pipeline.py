from __future__ import annotations

import os

import numpy as np

from .codecs import get_codec
from .io import (
    atomic_write_bytes,
    checksum_file,
    pad_ghost_cells,
    read_raw_binary,
    strip_ghost_cells,
    write_raw_binary,
)
from .metadata import FieldMetadata, metadata_path_for


def check_decompressed(array: np.ndarray, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Raise unless a decompressed array has the expected shape and dtype."""
    if array.shape != tuple(shape):
        raise ValueError(f"decompressed shape {array.shape} does not match expected {tuple(shape)}")
    if array.dtype != np.dtype(dtype):
        raise ValueError(f"decompressed dtype {array.dtype} does not match expected {dtype}")
    return array


def roundtrip(array: np.ndarray, codec: str, mode: str, param: float) -> tuple[bytes, np.ndarray]:
    """Compress and decompress in memory; returns (compressed bytes, reconstruction)."""
    c = get_codec(codec)
    compressed = c.compress(array, mode, param)
    dtype = str(array.dtype)
    return compressed, check_decompressed(c.decompress(compressed, array.shape, dtype), array.shape, dtype)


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
    compressed = c.compress(array, mode, param)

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
