import os
import tempfile

import numpy as np
import pytest

from turbcompress.io import (
    checksum_file,
    pad_ghost_cells,
    read_raw_binary,
    read_raw_binary_chunked,
    strip_ghost_cells,
    write_raw_binary,
)


def test_roundtrip_c_order():
    arr = np.random.rand(4, 5, 6).astype(np.float64)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        path = f.name
    try:
        write_raw_binary(path, arr, order="C")
        loaded = read_raw_binary(path, arr.shape, "float64", "C")
        np.testing.assert_array_equal(arr, loaded)
    finally:
        os.unlink(path)


def test_roundtrip_f_order():
    arr = np.random.rand(4, 5, 6).astype(np.float64)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        path = f.name
    try:
        write_raw_binary(path, arr, order="F")
        loaded = read_raw_binary(path, arr.shape, "float64", "F")
        np.testing.assert_array_equal(arr, loaded)
    finally:
        os.unlink(path)


def test_chunked_reader_covers_full_array():
    arr = np.arange(60, dtype=np.float64).reshape(3, 4, 5)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        path = f.name
    try:
        write_raw_binary(path, arr)
        chunks = list(read_raw_binary_chunked(path, arr.shape, "float64", "C", chunk_axis=0, chunk_size=1))
        assert len(chunks) == 3
        reconstructed = np.concatenate(chunks, axis=0)
        np.testing.assert_array_equal(arr, reconstructed)
    finally:
        os.unlink(path)


def test_strip_ghost_cells():
    arr = np.ones((10, 10, 10))
    arr[0, :, :] = 99
    arr[-1, :, :] = 99
    stripped = strip_ghost_cells(arr, ghost=(1, 0, 0))
    assert stripped.shape == (8, 10, 10)
    assert (stripped == 1).all()


def test_strip_no_ghost():
    arr = np.ones((5, 5, 5))
    stripped = strip_ghost_cells(arr, ghost=(0, 0, 0))
    np.testing.assert_array_equal(arr, stripped)


def test_pad_ghost_cells_roundtrip():
    arr = np.ones((8, 10, 10))
    padded = pad_ghost_cells(arr, ghost=(1, 0, 0), fill=0.0)
    assert padded.shape == (10, 10, 10)
    stripped = strip_ghost_cells(padded, ghost=(1, 0, 0))
    np.testing.assert_array_equal(arr, stripped)


def test_checksum_deterministic():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"hello world")
        path = f.name
    try:
        c1 = checksum_file(path)
        c2 = checksum_file(path)
        assert c1 == c2
        assert len(c1) == 64  # sha256 hex
    finally:
        os.unlink(path)
