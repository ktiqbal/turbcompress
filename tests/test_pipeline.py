import json
import os

import numpy as np
import pytest

from turbcompress.codecs import get_codec
from turbcompress.metadata import FieldMetadata, metadata_path_for
from turbcompress.pipeline import (
    CONSTANT_FIELD_BOUND,
    compress_array,
    compress_file,
    decompress_file,
    resolve_mode,
    roundtrip,
)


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


# ---------------------------------------------------------------------------
# std mode
# ---------------------------------------------------------------------------


def _turbulent(shape=(24, 20, 16), seed=3):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(0, 2 * np.pi, n) for n in shape], indexing="ij")
    return np.sin(x) * np.cos(2 * y) + 0.3 * np.sin(5 * z + x) + 0.05 * rng.standard_normal(shape)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("scale, offset", [(1e-3, 0.0), (1.0, 5.0), (1e3, 0.0)])
@pytest.mark.parametrize("kappa", [1e-2, 1e-3])
def test_std_mode_bounds_error_by_kappa_times_std(codec, dtype, scale, offset, kappa):
    arr = np.asfortranarray(scale * (_turbulent() + offset)).astype(dtype)
    std = np.std(arr.astype(np.float64))
    data, rec, resolved = roundtrip(arr, codec.name, "std", kappa)

    assert resolved.field_std == pytest.approx(std, rel=1e-12)
    assert resolved.abs_bound == pytest.approx(kappa * std, rel=1e-12)
    err = np.abs(arr.astype(np.float64) - rec).max()
    assert 0.05 * kappa * std < err <= kappa * std  # lossy at the intended scale, not just tiny
    assert data == get_codec(codec.name).compress(arr, codec.mode, resolved.abs_bound)


def test_std_mode_is_scale_invariant(codec):
    arr = _turbulent()
    size, scaled_size = (len(roundtrip(a, codec.name, "std", 1e-3)[0]) for a in (arr, 1024 * arr))
    assert scaled_size == pytest.approx(size, rel=0.01)


def test_std_of_large_float32_field_is_computed_in_double():
    # float32 accumulation over a large mean loses the small fluctuation
    arr = np.asfortranarray(1e4 + _turbulent((64, 64, 64))).astype(np.float32)
    std = np.std(arr.astype(np.float64))
    assert resolve_mode(arr, "zfp", "std", 1e-3).field_std == pytest.approx(std, rel=1e-10)


def test_std_sidecar_records_request_and_bound_and_ignores_ghost_cells(tmp_path, codec):
    core = _turbulent()
    arr = np.pad(core, [(1, 1), (0, 0), (0, 0)], constant_values=999.0)
    _, out_path, meta = _compress(tmp_path, codec, arr, mode="std", param=1e-3, ghost=(1, 0, 0))
    assert FieldMetadata.from_json(metadata_path_for(out_path)) == meta
    assert (meta.mode, meta.param, meta.notes) == ("std", 1e-3, None)
    assert meta.field_std == pytest.approx(core.std())
    assert meta.abs_bound == pytest.approx(1e-3 * core.std())
    decompress_file(out_path, str(tmp_path / "rec.bin"))
    rec = np.fromfile(tmp_path / "rec.bin").reshape(core.shape, order="F")
    assert np.abs(rec - core).max() <= meta.abs_bound


def test_sidecar_abs_bound_of_native_modes(tmp_path, codec):
    _, _, meta = _compress(tmp_path, codec, _rand_field())
    assert (meta.abs_bound, meta.field_std) == (codec.tight, None)
    assert resolve_mode(_rand_field(), "zfp", "fixed_rate", 8).abs_bound is None


@pytest.mark.parametrize("value", [0.0, 0.1])
def test_std_mode_constant_field_uses_fixed_bound(tmp_path, codec, value):
    arr = np.full((12, 12, 12), value)
    _, out_path, meta = _compress(tmp_path, codec, arr, mode="std", param=1e-3)
    assert (meta.field_std, meta.abs_bound) == (0.0, CONSTANT_FIELD_BOUND)
    assert "constant field" in meta.notes
    decompress_file(out_path, str(tmp_path / "rec.bin"))
    assert np.abs(np.fromfile(tmp_path / "rec.bin") - value).max() <= CONSTANT_FIELD_BOUND


def test_std_mode_rejects_bad_input(codec):
    arr = _turbulent()
    for kappa in (0.0, -1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kappa_eps"):
            resolve_mode(arr, codec.name, "std", kappa)
    for bad in (np.nan, np.inf):
        arr[3, 3, 3] = bad
        with pytest.raises(ValueError, match="NaN or Inf"):
            resolve_mode(arr, codec.name, "std", 1e-3)
