import json
import os
from importlib.metadata import version

import numpy as np
import pytest

from turbcompress.metadata import FieldMetadata, metadata_path_for
from turbcompress.pipeline import compress_file, decompress_file


def _rand_field(shape=(8, 8, 8)):
    return np.random.default_rng(42).random(shape).astype(np.float64)


def _compress(tmp_path, arr, **kw):
    in_path = str(tmp_path / "field.bin")
    out_path = str(tmp_path / "field.bin.zfp")
    arr.tofile(in_path)
    args = dict(shape=arr.shape, dtype=str(arr.dtype), codec="zfp", mode="fixed_accuracy", param=1e-6)
    meta = compress_file(in_path, out_path, **{**args, **kw})
    return in_path, out_path, meta


def test_compress_file_writes_meta(tmp_path):
    arr = _rand_field()
    in_path, out_path, meta = _compress(tmp_path, arr)
    assert os.path.exists(out_path)
    assert FieldMetadata.from_json(metadata_path_for(out_path)) == meta
    assert meta.shape == arr.shape
    assert (meta.codec, meta.mode, meta.param) == ("zfp", "fixed_accuracy", 1e-6)
    assert meta.codec_version == version("zfpy")
    assert meta.source_checksum is not None
    assert meta.source_path == os.path.abspath(in_path)
    assert sorted(os.listdir(tmp_path)) == ["field.bin", "field.bin.zfp", "field.bin.zfp.meta.json"]


def test_compress_decompress_file_roundtrip(tmp_path):
    arr = _rand_field()
    _, out_path, _ = _compress(tmp_path, arr)
    rec_path = str(tmp_path / "rec.bin")
    decompress_file(out_path, rec_path)
    rec = np.fromfile(rec_path, dtype=np.float64).reshape(arr.shape)
    assert np.abs(arr - rec).max() <= 1e-6


def test_f_order_float32_roundtrip_keeps_layout(tmp_path):
    shape = (16, 8, 12)
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    arr = (np.sin(6 * x) * np.cos(3 * y) + z).astype(np.float32)
    in_path = str(tmp_path / "f.bin")
    arr.ravel(order="F").tofile(in_path)
    out_path = str(tmp_path / "f.bin.zfp")
    compress_file(in_path, out_path, shape, "float32", "zfp", "fixed_accuracy", 1e-4, order="F")
    decompress_file(out_path, str(tmp_path / "rec.bin"))
    rec = np.fromfile(tmp_path / "rec.bin", dtype=np.float32)
    assert rec.size == arr.size
    assert np.abs(rec.reshape(shape, order="F") - arr).max() <= 1e-4


def test_compress_file_strips_ghost(tmp_path):
    core = np.random.default_rng(7).random((8, 8, 8))
    arr = np.pad(core, [(1, 1), (0, 0), (0, 0)], constant_values=999.0)
    _, out_path, meta = _compress(tmp_path, arr, shape=arr.shape, ghost=(1, 0, 0))
    assert meta.shape == (8, 8, 8)
    decompress_file(out_path, str(tmp_path / "rec.bin"), restore_ghost=True)
    rec = np.fromfile(tmp_path / "rec.bin").reshape(arr.shape)
    assert np.abs(rec[1:-1] - core).max() <= 1e-6
    assert (rec[0] == 0).all() and (rec[-1] == 0).all()


def test_decompress_rejects_unknown_codec_in_sidecar(tmp_path):
    _, out_path, _ = _compress(tmp_path, _rand_field())
    meta_path = metadata_path_for(out_path)
    d = json.load(open(meta_path))
    d["codec"] = "nope"
    json.dump(d, open(meta_path, "w"))
    with pytest.raises(ValueError, match="nope"):
        decompress_file(out_path, str(tmp_path / "rec.bin"))
    assert not (tmp_path / "rec.bin").exists()


def test_decompress_checks_shape_against_sidecar(tmp_path):
    _, out_path, _ = _compress(tmp_path, _rand_field())
    meta_path = metadata_path_for(out_path)
    d = json.load(open(meta_path))
    d["shape"] = [4, 8, 16]
    json.dump(d, open(meta_path, "w"))
    with pytest.raises(ValueError, match="shape"):
        decompress_file(out_path, str(tmp_path / "rec.bin"))
