import json

import pytest

from turbcompress.metadata import (
    FieldMetadata,
    TensorField,
    TensorMetadata,
    metadata_path_for,
    tensor_metadata_path,
)


def _meta(**kw):
    return FieldMetadata(**{"shape": (8, 8, 8), "dtype": "float32", "codec": "zfp",
                            "mode": "fixed_accuracy", "param": 1e-4, **kw})


def test_metadata_path_convention():
    assert metadata_path_for("foo.zfp") == "foo.zfp.meta.json"
    assert metadata_path_for("/some/dir/bar.sz3") == "/some/dir/bar.sz3.meta.json"


def test_roundtrip_json(tmp_path):
    meta = _meta(
        shape=(32, 64, 128), dtype="float64", order="F", codec_version="1.0.1",
        source_checksum="abc123", source_path="/data/field.bin",
        ghost_cells=(1, 0, 1), notes="test run",
    )
    path = str(tmp_path / "m.json")
    meta.to_json(path)
    assert FieldMetadata.from_json(path) == meta
    assert sorted(tmp_path.iterdir()) == [tmp_path / "m.json"]  # no .tmp left


def test_roundtrip_optional_none(tmp_path):
    path = str(tmp_path / "m.json")
    _meta().to_json(path)
    loaded = FieldMetadata.from_json(path)
    assert loaded.codec_version is None
    assert loaded.source_checksum is None and loaded.source_path is None and loaded.notes is None


def test_sidecar_without_bound_keys_still_loads(tmp_path):
    path = tmp_path / "m.json"
    _meta().to_json(str(path))
    d = json.loads(path.read_text())
    del d["abs_bound"], d["field_std"]
    path.write_text(json.dumps(d))
    loaded = FieldMetadata.from_json(str(path))
    assert (loaded.param, loaded.abs_bound, loaded.field_std) == (1e-4, None, None)


def test_4d_shape(tmp_path):
    path = str(tmp_path / "m.json")
    _meta(shape=(10, 32, 32, 32)).to_json(path)
    assert FieldMetadata.from_json(path).shape == (10, 32, 32, 32)


def test_old_zfp_sidecar_is_reported_clearly(tmp_path):
    path = tmp_path / "old.zfp.meta.json"
    path.write_text(json.dumps({
        "shape": [8, 8, 8], "dtype": "float64", "order": "C",
        "zfp_mode": "fixed_accuracy", "zfp_param": 1e-4, "zfp_version": "1.0.1",
        "zfpy_version": "1.0.1", "source_checksum": None, "source_path": None,
        "ghost_cells": [0, 0, 0], "notes": None,
    }))
    with pytest.raises(ValueError, match="older"):
        FieldMetadata.from_json(str(path))


def _tensor_meta(**kw):
    d = dict(
        format_version=1, input="stress", model="fene-p", L2=3600.0, peterlin="L2", modulus=2.2e-6,
        shape=(4, 5, 6), dtype="float64", order="F", arrays_per_file=7, trailer_bytes=24,
        sources={"xx": {"path": "/d/fls", "index": 0}, "yy": {"path": "/d/fls", "index": 3},
                 "zz": {"path": "/d/fls", "index": 5}, "yz": {"path": "/d/fls", "index": 4}},
        source_checksums={"/d/fls": "abc"}, tol=1e-3, codec="sz3", mode="abs", codec_version="1.1.0",
        diag_mode="auto", use_matrix_log=True, trace_field=None, trace_correction=None,
        constants={"r_max": 0.999}, plan={"xx": "trace_comp", "yy": "trace_comp", "zz": "trace_comp",
                                          "yz": "atanh_corr"},
        fields=[TensorField("trace_u", "trace_comp_u", 3e-4, (), "s.trace_u.sz3", "h1", 10),
                TensorField("atanh_r_yz", "atanh_corr", 5e-4, ("yy", "zz"), "s.atanh_r_yz.sz3", "h2", 20)],
        counts={"clipped_trace": 0}, input_stats={"min_diag": 0.5}, original_bytes=960,
    )
    d.update(kw)
    return TensorMetadata(**d)


def test_tensor_metadata_roundtrip(tmp_path):
    path = tensor_metadata_path(str(tmp_path / "snap"))
    assert path.endswith("snap.tensor.json")
    meta = _tensor_meta()
    meta.to_json(path)
    assert TensorMetadata.from_json(path) == meta


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(extra=1), "unexpected keys \\['extra'\\]"),
    (lambda d: d.pop("tol"), "missing keys \\['tol'\\]"),
    (lambda d: d["fields"][0].update(extra=1), "fields\\[0\\]"),
    (lambda d: d["sources"]["xx"].update(offset=8), "sources.xx"),
    (lambda d: d.update(format_version=2), "format_version"),
    (lambda d: d.update(input="velocity"), "input quantity"),
    (lambda d: d["fields"][1].update(deps=["xx", "xy"]), "unknown components \\['xy'\\]"),
])
def test_tensor_metadata_rejects_invalid(tmp_path, mutate, match):
    path = str(tmp_path / "g.tensor.json")
    _tensor_meta().to_json(path)
    d = json.load(open(path))
    mutate(d)
    json.dump(d, open(path, "w"))
    with pytest.raises(ValueError, match=match):
        TensorMetadata.from_json(path)


def test_field_sidecar_is_not_a_tensor_group(tmp_path):
    path = str(tmp_path / "m.json")
    _meta().to_json(path)
    with pytest.raises(ValueError, match="not a turbcompress tensor group"):
        TensorMetadata.from_json(path)
