from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


def read_raw_binary(
    path: str,
    shape: tuple[int, ...],
    dtype: str = "float32",
    order: str = "F",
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


@dataclass(frozen=True)
class RawLayout:
    """Headerless raw file holding arrays_per_file arrays of one shape/dtype, then trailer_bytes."""

    shape: tuple[int, ...]
    dtype: str
    order: str = "F"
    arrays_per_file: int = 1
    trailer_bytes: int = 0

    def __post_init__(self):
        if self.arrays_per_file < 1:
            raise ValueError(f"arrays_per_file must be >= 1, got {self.arrays_per_file}")
        if self.trailer_bytes < 0:
            raise ValueError(f"trailer_bytes must be >= 0, got {self.trailer_bytes}")
        if self.order not in ("C", "F"):
            raise ValueError(f"order must be C or F, got {self.order!r}")

    @property
    def array_nbytes(self) -> int:
        return expected_nbytes(self.shape, self.dtype)

    @property
    def file_nbytes(self) -> int:
        return self.arrays_per_file * self.array_nbytes + self.trailer_bytes


def check_layout_size(path: str, layout: RawLayout) -> None:
    size = os.path.getsize(path)
    if size != layout.file_nbytes:
        raise ValueError(
            f"{path} is {size:,} bytes, but {layout.arrays_per_file} array(s) of shape "
            f"{tuple(layout.shape)} {np.dtype(layout.dtype).name} + {layout.trailer_bytes} "
            f"trailer bytes is {layout.file_nbytes:,} bytes"
        )


def open_array(path: str, layout: RawLayout, index: int = 0) -> np.memmap:
    """Read-only memmap of array number `index` (0-based) in a file with this layout."""
    if not 0 <= index < layout.arrays_per_file:
        raise ValueError(
            f"array index {index} out of range for a file of {layout.arrays_per_file} array(s)"
        )
    check_layout_size(path, layout)
    return np.memmap(
        path, dtype=np.dtype(layout.dtype), mode="r",
        offset=index * layout.array_nbytes, shape=tuple(layout.shape), order=layout.order,
    )


@contextmanager
def atomic_writer(path: str):
    """Open a temp file for streamed binary writes; on success it is fsynced and renamed to path.

    The data and the rename are fsynced, so the file survives a crash once the block exits
    (batch-compress --delete relies on that before removing the source). On an exception
    the temp file is removed and path is left untouched.
    """
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)
    dir_fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Write via a temp file + rename, so an interrupted write never leaves a truncated file."""
    with atomic_writer(path) as f:
        f.write(data)


def write_raw_binary(path: str, array: np.ndarray, order: str = "F") -> None:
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
