from __future__ import annotations

import getpass
import os
import shlex
import socket
import sys
from datetime import datetime
from importlib.metadata import version
from typing import Optional

import numpy as np

from .codecs import get_codec


class RunLog:
    """Human-readable record of one batch run: OUT_DIR/run_<YYYYmmdd-HHMMSS>.txt.

    Lines are appended (and flushed) as the run progresses: settings first, then
    one row per file as it finishes, then a summary ending in a "status:" line.
    A log without the "status:" line is a run that was interrupted.
    """

    def __init__(self, out_dir: str, operation: str) -> None:
        self.operation = operation
        self.start = datetime.now().astimezone()
        stamp = f"{self.start:%Y%m%d-%H%M%S}"
        os.makedirs(out_dir, exist_ok=True)
        # create the file exclusively; runs started in the same second get _2, _3, ...
        n = 1
        while True:
            self.run_id = stamp if n == 1 else f"{stamp}_{n}"
            self.path = os.path.join(out_dir, f"run_{self.run_id}.txt")
            try:
                open(self.path, "x").close()
                break
            except FileExistsError:
                n += 1

    def _write(self, line: str = "") -> None:
        with open(self.path, "a") as f:
            f.write(line + "\n")

    def header(self, settings: dict, codecs: list[str]) -> None:
        """codecs: names of the codecs this run uses, whose versions are recorded."""
        self._write(f"# turbcompress {self.operation} run settings")
        fields = {
            "operation": self.operation,
            "start": self.start.isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "user": getpass.getuser(),
            "command": shlex.join([sys.executable] + sys.argv),
            "cwd": os.getcwd(),
            "versions": (
                f"python {sys.version.split()[0]}, numpy {np.__version__}, "
                f"turbcompress {version('turbcompress')}"
                + "".join(f", {c} {get_codec(c).version()}" for c in codecs)
            ),
            **settings,
        }
        for key, value in fields.items():
            self._write(f"{key + ':':<18}{value}")
        self._write()
        self._write("# per-file results (file original_bytes compressed_bytes ratio status)")

    def row(
        self,
        name: str,
        status: str,
        orig: Optional[int] = None,
        comp: Optional[int] = None,
        error: Optional[str] = None,
        deleted: bool = False,
    ) -> None:
        if status == "ok":
            ratio = f"{orig / comp:.4f}" if orig and comp else "-"
            self._write(
                f"{name} {orig if orig is not None else '-'} {comp if comp is not None else '-'} {ratio} ok"
                + (" deleted" if deleted else "")
            )
        else:
            # keep the whole error on one line so each file stays one row
            msg = " ".join(str(error).split())
            self._write(f"{name} - - - FAILED: {msg}")

    def summary(
        self,
        n_files: int,
        failed: list[str],
        total_orig: int,
        total_comp: int,
        n_deleted: Optional[int] = None,
    ) -> None:
        self._write()
        self._write("# summary")
        self._write(f"{'end:':<18}{datetime.now().astimezone().isoformat(timespec='seconds')}")
        self._write(f"{'files_ok:':<18}{n_files - len(failed)} / {n_files}")
        self._write(f"{'original_total:':<18}{total_orig}")
        self._write(f"{'compressed_total:':<18}{total_comp}")
        if total_comp > 0:
            self._write(f"{'overall_ratio:':<18}{total_orig / total_comp:.4f}")
        if n_deleted is not None:
            self._write(f"{'sources_deleted:':<18}{n_deleted}")
        self._write(f"{'failed:':<18}{' '.join(failed) or 'none'}")
        status = "complete" if not failed else "complete with failures"
        self._write(f"{'status:':<18}{status}")
