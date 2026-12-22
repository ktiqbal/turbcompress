import os
import tempfile

import numpy as np
import pytest

from turbcompress.io import (
    RawLayout,
    atomic_writer,
    checksum_file,
    open_array,
    pad_ghost_cells,
    read_raw_binary,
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


def test_read_raw_binary_defaults_to_float32(tmp_path):
    arr = np.arange(24, dtype=np.float32)
    path = str(tmp_path / "f.bin")
    arr.tofile(path)
    loaded = read_raw_binary(path, (2, 3, 4))
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded.ravel(order="F"), arr)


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


def _packed_file(path, arrays, order, trailer=b""):
    with open(path, "wb") as f:
        for a in arrays:
            f.write(a.ravel(order=order).tobytes())
        f.write(trailer)


@pytest.mark.parametrize("order", ["C", "F"])
def test_open_array_picks_kth_array_of_packed_file(tmp_path, order):
    shape = (3, 4, 5)
    arrays = [np.random.default_rng(k).random(shape) for k in range(3)]
    path = str(tmp_path / "packed.bin")
    _packed_file(path, arrays, order, trailer=b"\x01" * 24)
    layout = RawLayout(shape, "float64", order, arrays_per_file=3, trailer_bytes=24)
    for k in range(3):
        np.testing.assert_array_equal(open_array(path, layout, k), arrays[k])


def test_open_array_is_read_only(tmp_path):
    path = str(tmp_path / "a.bin")
    np.zeros(8).tofile(path)
    mm = open_array(path, RawLayout((2, 4), "float64"))
    with pytest.raises(ValueError):
        mm[0, 0] = 1.0


@pytest.mark.parametrize("extra", [-1, 1])
def test_open_array_rejects_size_mismatch(tmp_path, extra):
    path = str(tmp_path / "a.bin")
    _packed_file(path, [np.zeros((2, 3)), np.zeros((2, 3))], "F", trailer=b"\0" * (8 + extra))
    layout = RawLayout((2, 3), "float64", arrays_per_file=2, trailer_bytes=8)
    with pytest.raises(ValueError, match=f"{104 + extra} bytes.*104 bytes"):
        open_array(path, layout, 0)


def test_open_array_rejects_index_out_of_range(tmp_path):
    path = str(tmp_path / "a.bin")
    np.zeros(12).tofile(path)
    with pytest.raises(ValueError, match="out of range"):
        open_array(path, RawLayout((2, 3), "float64", arrays_per_file=2), 2)


def test_raw_layout_rejects_bad_values():
    with pytest.raises(ValueError):
        RawLayout((2,), "float64", arrays_per_file=0)
    with pytest.raises(ValueError):
        RawLayout((2,), "float64", trailer_bytes=-1)


def test_atomic_writer_commits_on_success(tmp_path):
    path = str(tmp_path / "out.bin")
    with atomic_writer(path) as f:
        f.write(b"ab")
        f.write(b"cd")
    assert open(path, "rb").read() == b"abcd"
    assert os.listdir(tmp_path) == ["out.bin"]


def test_atomic_writer_leaves_nothing_on_error(tmp_path):
    path = str(tmp_path / "out.bin")
    with pytest.raises(RuntimeError):
        with atomic_writer(path) as f:
            f.write(b"partial")
            raise RuntimeError("boom")
    assert os.listdir(tmp_path) == []


def test_atomic_writer_keeps_old_file_on_error(tmp_path):
    path = tmp_path / "out.bin"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError):
        with atomic_writer(str(path)) as f:
            f.write(b"new")
            raise RuntimeError("boom")
    assert path.read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["out.bin"]
