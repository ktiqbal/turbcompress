from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

ZfpMode = Literal["fixed_rate", "fixed_precision", "fixed_accuracy", "reversible"]


@dataclass
class FieldMetadata:
    shape: tuple[int, ...]
    dtype: str
    order: Literal["C", "F"] = "C"
    zfp_mode: ZfpMode = "fixed_accuracy"
    zfp_param: float | int = 1e-4
    zfp_version: str = "1.0.1"
    zfpy_version: str = "1.0.1"
    source_checksum: Optional[str] = None
    source_path: Optional[str] = None
    ghost_cells: tuple[int, int, int] = (0, 0, 0)
    notes: Optional[str] = None

    def to_json(self, path: str) -> None:
        d = asdict(self)
        d["shape"] = list(d["shape"])
        d["ghost_cells"] = list(d["ghost_cells"])
        # temp file + rename, so a sidecar is never left half-written
        with open(path + ".tmp", "w") as f:
            json.dump(d, f, indent=2)
        os.replace(path + ".tmp", path)

    @classmethod
    def from_json(cls, path: str) -> "FieldMetadata":
        with open(path) as f:
            d = json.load(f)
        d["shape"] = tuple(d["shape"])
        d["ghost_cells"] = tuple(d["ghost_cells"])
        return cls(**d)


def metadata_path_for(compressed_path: str) -> str:
    """Convention: foo.zfp -> foo.zfp.meta.json"""
    return compressed_path + ".meta.json"
