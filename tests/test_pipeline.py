import json
import os

import numpy as np
import pytest

from turbcompress.codecs import get_codec
from turbcompress.metadata import FieldMetadata, metadata_path_for
from turbcompress.pipeline import compress_array, compress_file, decompress_file


def _rand_field(shape=(8, 8, 8)):
    return np.random.default_rng(42).random(shape).astype(np.float64)


def _compress(tmp_path, codec, arr, **kw):
    in_path = str(tmp_path / "field.bin")
    out_path = str(tmp_path / f"field.bin{codec.ext}")
    arr.ravel(order="F").tofile(in_path)
    args = dict(shape=arr.shape, dtype=str(arr.dtype), codec=codec.name, mode=codec.mode, param=codec.tight)
    meta = compress_file(in_path, out_path, **{**args, **kw})
    return in_path, out_path, meta


def test_compress_file_writes_meta(tmp_path, codec):
    arr = _rand_field()
    in_path, out_path, meta = _compress(tmp_path, codec, arr)
    assert FieldMetadata.from_json(metadata_path_for(out_path)) == meta
    assert meta.shape == arr.shape
    assert (meta.codec, meta.mode, meta.param) == (codec.name, codec.mode, codec.tight)
    assert meta.codec_version == get_codec(codec.name).version()
    assert meta.source_checksum is not None
    assert meta.source_path == os.path.abspath(in_path)
    name = f"field.bin{codec.ext}"
    assert sorted(os.listdir(tmp_path)) == ["field.bin", name, name + ".meta.json"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_compress_decompress_file_roundtrip(tmp_path, codec, dtype):
    arr = _rand_field().astype(dtype)
    _, out_path, _ = _compress(tmp_path, codec, arr)
    rec_path = str(tmp_path / "rec.bin")
    decompress_file(out_path, rec_path)
    rec = np.fromfile(rec_path, dtype=dtype).reshape(arr.shape, order="F")
    assert np.abs(arr.astype(np.float64) - rec).max() <= codec.tight


def test_f_order_float32_roundtrip_keeps_layout(tmp_path, codec):
    shape = (16, 8, 12)
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    arr = (np.sin(6 * x) * np.cos(3 * y) + z).astype(np.float32)
    in_path = str(tmp_path / "f.bin")
    arr.ravel(order="F").tofile(in_path)
    out_path = str(tmp_path / f"f.bin{codec.ext}")
    compress_file(in_path, out_path, shape, "float32", codec.name, codec.mode, 1e-4, order="F")
    decompress_file(out_path, str(tmp_path / "rec.bin"))
    rec = np.fromfile(tmp_path / "rec.bin", dtype=np.float32)
    assert rec.size == arr.size
    assert np.abs(rec.reshape(shape, order="F") - arr).max() <= 1e-4


def test_compress_file_strips_ghost(tmp_path, codec):
    core = np.random.default_rng(7).random((8, 8, 8))
    arr = np.pad(core, [(1, 1), (0, 0), (0, 0)], constant_values=999.0)
    _, out_path, meta = _compress(tmp_path, codec, arr, shape=arr.shape, ghost=(1, 0, 0))
    assert meta.shape == (8, 8, 8)
    decompress_file(out_path, str(tmp_path / "rec.bin"), restore_ghost=True)
    rec = np.fromfile(tmp_path / "rec.bin").reshape(arr.shape, order="F")
    assert np.abs(rec[1:-1] - core).max() <= codec.tight
    assert (rec[0] == 0).all() and (rec[-1] == 0).all()


def test_decompress_rejects_unknown_codec_in_sidecar(tmp_path, codec):
    _, out_path, _ = _compress(tmp_path, codec, _rand_field())
    meta_path = metadata_path_for(out_path)
    d = json.load(open(meta_path))
    d["codec"] = "nope"
    json.dump(d, open(meta_path, "w"))
    with pytest.raises(ValueError, match="nope"):
        decompress_file(out_path, str(tmp_path / "rec.bin"))
    assert not (tmp_path / "rec.bin").exists()


def test_decompress_checks_shape_against_sidecar(tmp_path, codec):
    # same number of values, so only a check against the stream itself catches it
    _, out_path, _ = _compress(tmp_path, codec, _rand_field())
    meta_path = metadata_path_for(out_path)
    d = json.load(open(meta_path))
    d["shape"] = [4, 8, 16]
    json.dump(d, open(meta_path, "w"))
    with pytest.raises(ValueError, match="shape"):
        decompress_file(out_path, str(tmp_path / "rec.bin"))
    assert not (tmp_path / "rec.bin").exists()


def test_decompress_without_sidecar_names_it(tmp_path, codec):
    _, out_path, _ = _compress(tmp_path, codec, _rand_field())
    os.remove(metadata_path_for(out_path))
    with pytest.raises(FileNotFoundError, match=r"\.meta\.json"):
        decompress_file(out_path, str(tmp_path / "rec.bin"))
    assert not (tmp_path / "rec.bin").exists()


def test_compress_array_output_decodes_with_decompress_file(tmp_path, codec):
    arr = np.asfortranarray(_rand_field((6, 5, 4)))
    out_path = str(tmp_path / f"t.psi_xx{codec.ext}")
    meta = compress_array(arr, out_path, codec.name, codec.mode, codec.tight, order="F", notes="group g")
    assert FieldMetadata.from_json(metadata_path_for(out_path)) == meta
    assert (meta.dtype, meta.notes, meta.source_path, meta.source_checksum) == ("float64", "group g", None, None)
    decompress_file(out_path, str(tmp_path / "rec.bin"))
    rec = np.fromfile(tmp_path / "rec.bin").reshape(arr.shape, order="F")
    assert np.abs(rec - arr).max() <= codec.tight


def test_compress_file_records_canonical_dtype_name(tmp_path, codec):
    arr = _rand_field()
    _, _, meta = _compress(tmp_path, codec, arr, dtype="f8")
    assert meta.dtype == "float64"
