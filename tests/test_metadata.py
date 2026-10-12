import os
import tempfile

import pytest

from turbcompress.metadata import FieldMetadata, metadata_path_for


def test_metadata_path_convention():
    assert metadata_path_for("foo.zfp") == "foo.zfp.meta.json"
    assert metadata_path_for("/some/dir/bar.zfp") == "/some/dir/bar.zfp.meta.json"


def test_roundtrip_json():
    meta = FieldMetadata(
        shape=(32, 64, 128),
        dtype="float64",
        order="C",
        zfp_mode="fixed_accuracy",
        zfp_param=1e-4,
        source_checksum="abc123",
        source_path="/data/field.bin",
        ghost_cells=(1, 0, 1),
        notes="test run",
    )
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        meta.to_json(path)
        loaded = FieldMetadata.from_json(path)
        assert loaded.shape == meta.shape
        assert loaded.dtype == meta.dtype
        assert loaded.order == meta.order
        assert loaded.zfp_mode == meta.zfp_mode
        assert abs(loaded.zfp_param - meta.zfp_param) < 1e-15
        assert loaded.source_checksum == meta.source_checksum
        assert loaded.ghost_cells == meta.ghost_cells
        assert loaded.notes == meta.notes
    finally:
        os.unlink(path)


def test_roundtrip_optional_none():
    meta = FieldMetadata(
        shape=(8, 8, 8),
        dtype="float32",
    )
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        meta.to_json(path)
        loaded = FieldMetadata.from_json(path)
        assert loaded.source_checksum is None
        assert loaded.source_path is None
        assert loaded.notes is None
    finally:
        os.unlink(path)


def test_4d_shape():
    meta = FieldMetadata(shape=(10, 32, 32, 32), dtype="float64")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        meta.to_json(path)
        loaded = FieldMetadata.from_json(path)
        assert loaded.shape == (10, 32, 32, 32)
    finally:
        os.unlink(path)
