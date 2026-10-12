import json

import pytest

from turbcompress.metadata import FieldMetadata, metadata_path_for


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
