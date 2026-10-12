from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Literal, Optional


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
