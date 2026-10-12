import os
import tempfile

import numpy as np
import pytest

from turbcompress.compress import compress_array, compress_file, decompress_array, decompress_file
from turbcompress.metadata import FieldMetadata, metadata_path_for


def _rand_field(shape=(8, 8, 8)):
    return np.random.default_rng(42).random(shape).astype(np.float64)


def test_compress_decompress_fixed_accuracy():
    arr = _rand_field()
    tol = 1e-4
    compressed = compress_array(arr, "fixed_accuracy", tol)
    decompressed = decompress_array(compressed, arr.shape, str(arr.dtype))
    assert decompressed.shape == arr.shape
    assert np.abs(arr - decompressed).max() <= tol * 10  # zfp tolerance is a bound, not exact


def test_compress_decompress_fixed_rate():
    arr = _rand_field()
    compressed = compress_array(arr, "fixed_rate", 4.0)
    decompressed = decompress_array(compressed, arr.shape, str(arr.dtype))
    assert decompressed.shape == arr.shape


def test_compress_decompress_fixed_precision():
    arr = _rand_field()
    compressed = compress_array(arr, "fixed_precision", 20)
    decompressed = decompress_array(compressed, arr.shape, str(arr.dtype))
    assert decompressed.shape == arr.shape


def test_reversible_raises():
    arr = _rand_field()
    with pytest.raises(NotImplementedError):
        compress_array(arr, "reversible", 0)


def test_unknown_mode_raises():
    arr = _rand_field()
    with pytest.raises(ValueError):
        compress_array(arr, "bogus_mode", 1.0)  # type: ignore


def test_compress_file_writes_meta():
    arr = _rand_field()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        arr.tofile(in_path)

        meta = compress_file(in_path, out_path, arr.shape, "float64", "fixed_accuracy", 1e-4)

        assert os.path.exists(out_path)
        assert os.path.exists(metadata_path_for(out_path))
        assert meta.shape == arr.shape
        assert meta.source_checksum is not None


def test_compress_decompress_file_roundtrip():
    arr = _rand_field()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        rec_path = os.path.join(tmpdir, "field_rec.bin")
        arr.tofile(in_path)

        compress_file(in_path, out_path, arr.shape, "float64", "fixed_accuracy", 1e-6)
        decompress_file(out_path, rec_path)

        rec = np.fromfile(rec_path, dtype=np.float64).reshape(arr.shape)
        assert np.abs(arr - rec).max() < 1e-4


def test_compress_file_strips_ghost():
    rng = np.random.default_rng(7)
    core = rng.random((8, 8, 8))
    ghost_val = 999.0
    # build array with 1-cell ghost on axis 0
    arr = np.pad(core, [(1, 1), (0, 0), (0, 0)], constant_values=ghost_val)
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        arr.tofile(in_path)

        meta = compress_file(
            in_path, out_path,
            shape=arr.shape, dtype="float64", mode="fixed_accuracy", param=1e-4,
            ghost=(1, 0, 0),
        )
        # compressed shape should be the stripped shape
        assert meta.shape == (8, 8, 8)
