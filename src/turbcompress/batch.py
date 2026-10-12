from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Callable, Optional

from .compress import compress_file, decompress_file
from .manifest import Manifest, ManifestEntry
from .metadata import FieldMetadata, ZfpMode, metadata_path_for
from .runlog import RunLog

# Names a file must have to be processed (applied after the glob --pattern), so
# solver files that are not fields (grid.bin, restart fld_u.bin, ...) are never
# compressed by a broad pattern.
DEFAULT_FIELD_REGEX = r"^[A-Za-z0-9]+_fld_[0-9]+\.bin$"
DEFAULT_ZFP_REGEX = r"^[A-Za-z0-9]+_fld_[0-9]+\.bin\.zfp$"

DEFAULT_COMPRESS_PATTERN = "*_fld_*.bin"
DEFAULT_DECOMPRESS_PATTERN = "*.zfp"


# ---------------------------------------------------------------------------
# file selection
# ---------------------------------------------------------------------------


@dataclass
class Selection:
    files: list[str]                                   # paths to process, sorted by name
    skipped: list[str] = field(default_factory=list)   # names matched by pattern but not field_regex
    limited: list[str] = field(default_factory=list)   # paths left out by limit
    n_fields: int = 0                                  # field files before the limit

    def limit_str(self, limit: Optional[int]) -> str:
        label = "all" if limit is None else str(limit)
        return f"{label} ({len(self.files)} of {self.n_fields} selected field files)"


def select_files(
    input_dir: str,
    pattern: str,
    field_regex: Optional[str] = DEFAULT_FIELD_REGEX,
    limit: Optional[int] = None,
) -> Selection:
    """Glob input_dir/pattern, keep regular files whose name matches field_regex
    (None = keep all), then the first `limit` of them in name order (None = all)."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")
    if "/" in pattern:
        raise ValueError(f"pattern must be a file name glob, not a path: {pattern}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be a positive integer or None, got {limit}")

    matched = sorted(glob.glob(os.path.join(glob.escape(input_dir), pattern)))
    if not matched:
        raise FileNotFoundError(f"No files matching {pattern!r} in {input_dir!r}")

    regex = re.compile(field_regex) if field_regex else None
    files, skipped = [], []
    for p in matched:
        name = os.path.basename(p)
        if os.path.isfile(p) and (regex is None or regex.match(name)):
            files.append(p)
        else:
            skipped.append(name)
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} in {input_dir!r} also match "
            f"--field-regex {field_regex!r}"
        )

    n_fields = len(files)
    limited: list[str] = []
    if limit is not None:
        files, limited = files[:limit], files[limit:]
    return Selection(files=files, skipped=skipped, limited=limited, n_fields=n_fields)


# ---------------------------------------------------------------------------
# per-file workers (top level so multiprocessing can pickle them)
# ---------------------------------------------------------------------------


def _compress_one(args: tuple) -> dict:
    (in_path, out_path, shape, dtype, mode, param, order, ghost, compute_error) = args
    result = {
        "source_file": in_path,
        "compressed_file": out_path,
        "metadata_file": metadata_path_for(out_path),
        "original_bytes": None,
        "compressed_bytes": None,
        "compression_ratio": None,
        "max_abs_error": None,
        "status": "ok",
        "error": None,
    }
    # keep going past a bad file; the caller records the failure
    try:
        meta = compress_file(in_path, out_path, shape, dtype, mode, param, order, ghost)
        result["original_bytes"] = os.path.getsize(in_path)
        result["compressed_bytes"] = os.path.getsize(out_path)
        result["compression_ratio"] = result["original_bytes"] / result["compressed_bytes"]
        if compute_error:
            import numpy as np
            from .compress import decompress_array
            from .io import read_raw_binary, strip_ghost_cells
            orig = read_raw_binary(in_path, shape, dtype, order)
            with open(out_path, "rb") as f:
                data = f.read()
            dec = decompress_array(data, meta.shape, dtype)
            if any(g > 0 for g in ghost):
                g = tuple(ghost[i] if i < len(ghost) else 0 for i in range(orig.ndim))
                orig = strip_ghost_cells(orig, g)
            result["max_abs_error"] = float(np.abs(orig - dec).max())
    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def _decompress_one(args: tuple) -> dict:
    in_path, out_path = args
    result = {
        "source_file": in_path,
        "output_file": out_path,
        "original_bytes": None,     # size of the reconstructed raw file
        "compressed_bytes": None,
        "status": "ok",
        "error": None,
    }
    try:
        meta = FieldMetadata.from_json(metadata_path_for(in_path))
        # never overwrite the raw file this .zfp was made from
        src = meta.source_path
        if src and (
            os.path.abspath(out_path) == os.path.abspath(src)
            or (os.path.exists(out_path) and os.path.exists(src) and os.path.samefile(out_path, src))
        ):
            raise ValueError(
                f"refusing to overwrite the original source file {src}; "
                f"choose a different output directory"
            )
        decompress_file(in_path, out_path, meta=meta)
        result["original_bytes"] = os.path.getsize(out_path)
        result["compressed_bytes"] = os.path.getsize(in_path)
    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
    return result


@dataclass
class BatchResult:
    selection: Selection
    output_dir: str
    log_path: str
    manifest_path: Optional[str] = None
    results: list[dict] = field(default_factory=list)

    @property
    def failed(self) -> list[str]:
        return [os.path.basename(r["source_file"]) for r in self.results if r["status"] != "ok"]

    @property
    def total_original(self) -> int:
        return sum(r["original_bytes"] or 0 for r in self.results if r["status"] == "ok")

    @property
    def total_compressed(self) -> int:
        return sum(r["compressed_bytes"] or 0 for r in self.results if r["status"] == "ok")


def _run_jobs(fn, job_args: list, n_workers: int):
    """Yield results in input order as they finish."""
    if n_workers > 1:
        with Pool(n_workers) as pool:
            yield from pool.imap(fn, job_args)
    else:
        for a in job_args:
            yield fn(a)


# ---------------------------------------------------------------------------
# batch compress / decompress
# ---------------------------------------------------------------------------


def batch_compress(
    input_dir: str,
    output_dir: Optional[str],
    shape: tuple[int, ...],
    dtype: str,
    mode: ZfpMode,
    param: float,
    pattern: str = DEFAULT_COMPRESS_PATTERN,
    n_workers: int = 1,
    manifest_path: Optional[str] = None,
    compute_error: bool = False,
    order: str = "C",
    ghost: tuple[int, int, int] = (0, 0, 0),
    field_regex: Optional[str] = DEFAULT_FIELD_REGEX,
    limit: Optional[int] = None,
    selection: Optional[Selection] = None,
    progress: Optional[Callable[[dict], None]] = None,
) -> BatchResult:
    """Compress the selected files in input_dir, continuing past failed files.

    output_dir defaults to <input_dir>/zfp-compressed and manifest_path to
    <output_dir>/manifest.csv (appended to, one row per file as it finishes).
    Each run also writes <output_dir>/zfp_run_<timestamp>.txt (see RunLog).
    `progress`, if given, is called with each per-file result dict.
    """
    if selection is None:
        selection = select_files(input_dir, pattern, field_regex, limit)
    if output_dir is None:
        output_dir = os.path.join(input_dir, "zfp-compressed")
    if manifest_path is None:
        manifest_path = os.path.join(output_dir, "manifest.csv")
    # fail before writing anything if the manifest can't be appended to
    Manifest.check_header(manifest_path)
    os.makedirs(output_dir, exist_ok=True)

    log = RunLog(output_dir, "compress")
    log.header({
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "pattern": pattern,
        "field_regex": field_regex or "none",
        "skipped": " ".join(selection.skipped) or "none",
        "limit": selection.limit_str(limit),
        "zfp_mode": mode,
        "zfp_param": param,
        "dtype": dtype,
        "shape": " ".join(map(str, shape)),
        "order": order,
        "ghost": " ".join(map(str, ghost)),
        "workers": n_workers,
        "compute_error": compute_error,
        "manifest": os.path.abspath(manifest_path),
        "n_files": len(selection.files),
    })

    job_args = [
        (p, os.path.join(output_dir, os.path.basename(p) + ".zfp"),
         shape, dtype, mode, param, order, ghost, compute_error)
        for p in selection.files
    ]
    out = BatchResult(selection, output_dir, log.path, manifest_path)
    for r in _run_jobs(_compress_one, job_args, n_workers):
        out.results.append(r)
        log.row(os.path.basename(r["source_file"]), r["status"],
                r["original_bytes"], r["compressed_bytes"], r["error"])
        Manifest.append_row(manifest_path, ManifestEntry(
            source_file=os.path.abspath(r["source_file"]),
            compressed_file=os.path.abspath(r["compressed_file"]),
            metadata_file=os.path.abspath(r["metadata_file"]),
            zfp_mode=mode,
            zfp_param=param,
            compression_ratio=r["compression_ratio"],
            max_abs_error=r["max_abs_error"],
            timestamp=ManifestEntry.now_utc(),
            status=r["status"],
            error=r["error"],
            run_id=log.run_id,
        ))
        if progress:
            progress(r)
    log.summary(len(out.results), out.failed, out.total_original, out.total_compressed)
    return out


def batch_decompress(
    input_dir: str,
    output_dir: Optional[str] = None,
    pattern: str = DEFAULT_DECOMPRESS_PATTERN,
    n_workers: int = 1,
    field_regex: Optional[str] = DEFAULT_ZFP_REGEX,
    limit: Optional[int] = None,
    selection: Optional[Selection] = None,
    progress: Optional[Callable[[dict], None]] = None,
) -> BatchResult:
    """Decompress the selected .zfp files, continuing past failed files.

    output_dir defaults to <input_dir>/zfp-decompressed; output names drop the
    .zfp extension. A file whose output would overwrite the original source
    (sidecar source_path) is refused and recorded as failed.
    Each run writes <output_dir>/zfp_run_<timestamp>.txt (see RunLog).
    """
    if selection is None:
        selection = select_files(input_dir, pattern, field_regex, limit)
    if output_dir is None:
        output_dir = os.path.join(input_dir, "zfp-decompressed")
    os.makedirs(output_dir, exist_ok=True)

    log = RunLog(output_dir, "decompress")
    log.header({
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "pattern": pattern,
        "field_regex": field_regex or "none",
        "skipped": " ".join(selection.skipped) or "none",
        "limit": selection.limit_str(limit),
        "workers": n_workers,
        "n_files": len(selection.files),
    })

    # strip .zfp extension for output filename
    job_args = [
        (p, os.path.join(output_dir, os.path.splitext(os.path.basename(p))[0]))
        for p in selection.files
    ]
    out = BatchResult(selection, output_dir, log.path)
    for r in _run_jobs(_decompress_one, job_args, n_workers):
        out.results.append(r)
        log.row(os.path.basename(r["source_file"]), r["status"],
                r["original_bytes"], r["compressed_bytes"], r["error"])
        if progress:
            progress(r)
    log.summary(len(out.results), out.failed, out.total_original, out.total_compressed)
    return out
