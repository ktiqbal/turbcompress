from __future__ import annotations

import hashlib
import os
from typing import Generator

import numpy as np


def read_raw_binary(
    path: str,
    shape: tuple[int, ...],
    dtype: str = "float64",
    order: str = "C",
) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.dtype(dtype))
    n = int(np.prod(shape))
    if arr.size != n:
        raise ValueError(
            f"shape {tuple(shape)} has {n:,} values but {path} holds "
            f"{arr.size:,} {np.dtype(dtype).name} values"
        )
    return arr.reshape(shape, order=order)


def expected_nbytes(shape: tuple[int, ...], dtype: str) -> int:
    """Size in bytes of a raw file holding an array of this shape and dtype."""
    return int(np.prod(shape)) * np.dtype(dtype).itemsize


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Write via a temp file + rename, so an interrupted write never leaves a truncated file."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def read_raw_binary_chunked(
    path: str,
    shape: tuple[int, ...],
    dtype: str,
    order: str,
    chunk_axis: int = 0,
    chunk_size: int = 1,
) -> Generator[np.ndarray, None, None]:
    """Yield slices of size chunk_size along chunk_axis without loading the full array."""
    full = read_raw_binary(path, shape, dtype, order)
    n = shape[chunk_axis]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        yield np.take(full, range(start, end), axis=chunk_axis)


def write_raw_binary(path: str, array: np.ndarray, order: str = "C") -> None:
    # tofile() always writes in logical C order regardless of memory layout,
    # so we must ravel in the intended order first to get the correct byte sequence.
    atomic_write_bytes(path, np.asarray(array).ravel(order=order).tobytes())


def strip_ghost_cells(array: np.ndarray, ghost: tuple[int, ...]) -> np.ndarray:
    """Remove ghost[i] cells from each end of axis i."""
    slices = tuple(
        slice(g, s - g) if g > 0 else slice(None)
        for g, s in zip(ghost, array.shape)
    )
    return array[slices]


def pad_ghost_cells(
    array: np.ndarray, ghost: tuple[int, ...], fill: float = 0.0
) -> np.ndarray:
    """Re-add ghost[i] cells of constant fill to each end of axis i."""
    result = array
    for axis, g in enumerate(ghost):
        if g == 0:
            continue
        pad_shape = list(result.shape)
        pad_shape[axis] = g
        pad = np.full(pad_shape, fill, dtype=result.dtype)
        result = np.concatenate([pad, result, pad], axis=axis)
    return result


def checksum_file(path: str, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
