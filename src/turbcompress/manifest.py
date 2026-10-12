from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from typing import Optional


@dataclass
class ManifestEntry:
    source_file: str
    compressed_file: str
    metadata_file: str
    codec: str
    codec_version: Optional[str]
    mode: str
    param: float
    compression_ratio: Optional[float]
    max_abs_error: Optional[float]
    timestamp: str
    status: str = "ok"            # "ok" or "failed"
    error: Optional[str] = None   # failure message when status == "failed"
    run_id: Optional[str] = None  # links the row to OUT_DIR/run_<run_id>.txt

    @staticmethod
    def now_utc() -> str:
        return datetime.now(timezone.utc).isoformat()


FIELDNAMES = [f.name for f in fields(ManifestEntry)]


def _opt_float(value) -> Optional[float]:
    return float(value) if value not in ("", "None", None) else None


def _opt_str(value) -> Optional[str]:
    return value if value not in ("", "None", None) else None


class Manifest:
    def __init__(self, path: str) -> None:
        self.path = path
        self.entries: list[ManifestEntry] = []

    def add(self, entry: ManifestEntry) -> None:
        self.entries.append(entry)

    def save(self) -> None:
        if not self.entries:
            return
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for e in self.entries:
                writer.writerow(asdict(e))

    @staticmethod
    def check_header(path: str) -> None:
        """Raise if an existing manifest at path has a different column layout.

        Called before a run starts, so an incompatible file is reported up front
        instead of being appended to with mismatched columns.
        """
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != FIELDNAMES:
            raise ValueError(
                f"existing manifest {path} has a different column layout "
                f"(probably written by an older version); move or delete it, "
                f"or pass a different --manifest path"
            )

    @staticmethod
    def append_row(path: str, entry: ManifestEntry) -> None:
        """Append one entry, writing the header first if the file is new."""
        Manifest.check_header(path)
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if new:
                writer.writeheader()
            writer.writerow(asdict(entry))

    @classmethod
    def load(cls, path: str) -> "Manifest":
        m = cls(path)
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                m.entries.append(
                    ManifestEntry(
                        source_file=row["source_file"],
                        compressed_file=row["compressed_file"],
                        metadata_file=row["metadata_file"],
                        codec=row["codec"],
                        codec_version=_opt_str(row["codec_version"]),
                        mode=row["mode"],
                        param=float(row["param"]),
                        compression_ratio=_opt_float(row["compression_ratio"]),
                        max_abs_error=_opt_float(row["max_abs_error"]),
                        timestamp=row["timestamp"],
                        status=row["status"],
                        error=_opt_str(row["error"]),
                        run_id=_opt_str(row["run_id"]),
                    )
                )
        return m

    def to_json(self) -> str:
        return json.dumps([asdict(e) for e in self.entries], indent=2)
