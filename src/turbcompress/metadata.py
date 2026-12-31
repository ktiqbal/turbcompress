from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Literal, Optional

from .io import atomic_write_bytes


@dataclass
class FieldMetadata:
    shape: tuple[int, ...]
    dtype: str
    codec: str
    mode: str
    param: float
    codec_version: Optional[str] = None
    order: Literal["C", "F"] = "F"
    source_checksum: Optional[str] = None
    source_path: Optional[str] = None
    ghost_cells: tuple[int, int, int] = (0, 0, 0)
    notes: Optional[str] = None
    abs_bound: Optional[float] = None  # guaranteed max absolute error; None if the mode has none
    field_std: Optional[float] = None  # std mode only: abs_bound = param * field_std

    def to_json(self, path: str) -> None:
        d = asdict(self)
        d["shape"] = list(d["shape"])
        d["ghost_cells"] = list(d["ghost_cells"])
        atomic_write_bytes(path, json.dumps(d, indent=2).encode())

    @classmethod
    def from_json(cls, path: str) -> "FieldMetadata":
        with open(path) as f:
            d = json.load(f)
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown or "codec" not in d:
            raise ValueError(
                f"{path} is not a turbcompress sidecar (probably written by the older "
                f"zfp_toolbox/sz3_toolbox; unexpected keys: {', '.join(sorted(unknown)) or 'none'}); "
                f"recompress the source file"
            )
        d["shape"] = tuple(d["shape"])
        d["ghost_cells"] = tuple(d["ghost_cells"])
        return cls(**d)


def metadata_path_for(compressed_path: str) -> str:
    """Convention: foo.bin.zfp -> foo.bin.zfp.meta.json"""
    return compressed_path + ".meta.json"


TENSOR_FORMAT_VERSION = 1


@dataclass
class TensorField:
    """One compressed transformed field of a tensor group."""

    name: str
    transform: str
    eps: float
    deps: tuple[str, ...]
    file: str  # basename, next to the group file
    sha256: str
    compressed_bytes: int


@dataclass
class TensorMetadata:
    """Group file <prefix>.tensor.json: everything needed to invert a compressed tensor snapshot.

    Each field file also has an ordinary FieldMetadata sidecar; this file adds the routing,
    the model, the inputs and the transform parameters. Written last, so its presence means
    the group is complete.
    """

    format_version: int
    input: Literal["stress", "conformation"]
    model: str
    L2: Optional[float]
    peterlin: Optional[str]
    modulus: Optional[float]
    shape: tuple[int, ...]
    dtype: str
    order: Literal["C", "F"]
    arrays_per_file: int
    trailer_bytes: int
    sources: dict  # component -> {"path": abs path, "index": array index in the file}
    source_checksums: dict  # abs path -> sha256
    tol: float
    codec: str
    mode: str
    codec_version: str
    # requested routing settings (None = default); `plan` and `fields` hold the resolved routing
    diag_mode: str
    use_matrix_log: bool
    trace_field: Optional[bool]
    trace_correction: Optional[bool]
    constants: dict
    plan: dict  # component -> transform path
    fields: list  # TensorField, in decode order
    counts: dict
    input_stats: dict
    original_bytes: int

    def to_json(self, path: str) -> None:
        d = asdict(self)
        d["shape"] = list(d["shape"])
        for f in d["fields"]:
            f["deps"] = list(f["deps"])
        atomic_write_bytes(path, json.dumps(d, indent=2).encode())

    @classmethod
    def from_json(cls, path: str) -> "TensorMetadata":
        with open(path) as f:
            d = json.load(f)

        def check_keys(obj, expected, where):
            if not isinstance(obj, dict):
                raise ValueError(f"{path}: {where} must be an object")
            unknown, missing = set(obj) - expected, expected - set(obj)
            if unknown or missing:
                raise ValueError(
                    f"{path} is not a turbcompress tensor group file ({where}: "
                    f"unexpected keys {sorted(unknown)}, missing keys {sorted(missing)})"
                )

        check_keys(d, {f.name for f in fields(cls)}, "top level")
        if d["format_version"] != TENSOR_FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported format_version {d['format_version']!r}")
        if d["input"] not in ("stress", "conformation"):
            raise ValueError(f"{path}: unknown input quantity {d['input']!r}")
        if d["order"] not in ("C", "F"):
            raise ValueError(f"{path}: unknown order {d['order']!r}")
        for comp, src in d["sources"].items():
            check_keys(src, {"path", "index"}, f"sources.{comp}")
        field_keys = {f.name for f in fields(TensorField)}
        parsed = []
        for i, fd in enumerate(d["fields"]):
            check_keys(fd, field_keys, f"fields[{i}]")
            unknown_deps = set(fd["deps"]) - set(d["sources"])
            if unknown_deps:
                raise ValueError(f"{path}: field {fd['name']} depends on unknown components {sorted(unknown_deps)}")
            parsed.append(TensorField(**{**fd, "deps": tuple(fd["deps"])}))
        d["fields"] = parsed
        d["shape"] = tuple(d["shape"])
        return cls(**d)


def tensor_metadata_path(prefix: str) -> str:
    return prefix + ".tensor.json"
