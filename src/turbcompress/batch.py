from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Callable, Optional, Sequence, Union

from .codecs import CodecUnavailable, available_modes, codec_names, extension, get_codec, has_absolute_bound
from .manifest import Manifest, ManifestEntry
from .metadata import FieldMetadata, metadata_path_for
from .pipeline import compress_file, decompress_bytes, decompress_file, read_field
from .runlog import RunLog

# Names a file must have to be processed (applied after the glob --pattern), so
# solver files that are not fields (grid.bin, restart fld_u.bin, ...) are never
# compressed by a broad pattern.
DEFAULT_FIELD_REGEX = r"^[A-Za-z0-9]+_fld_[0-9]+\.bin$"
DEFAULT_COMPRESSED_REGEX = (
    r"^[A-Za-z0-9]+_fld_[0-9]+\.bin("
    + "|".join(re.escape(extension(c)) for c in codec_names())
    + ")$"
)

DEFAULT_COMPRESS_PATTERN = "*_fld_*.bin"
DEFAULT_DECOMPRESS_PATTERNS = tuple(f"*{extension(c)}" for c in codec_names())

Patterns = Union[str, Sequence[str]]


def patterns_str(pattern: Patterns) -> str:
    return pattern if isinstance(pattern, str) else " ".join(pattern)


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
    pattern: Patterns,
    field_regex: Optional[str] = DEFAULT_FIELD_REGEX,
    limit: Optional[int] = None,
) -> Selection:
    """Glob input_dir/pattern (one glob or several), keep regular files whose name
    matches field_regex (None = keep all), then the first `limit` of them in name
    order (None = all)."""
    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")
    for p in patterns:
        if "/" in p:
            raise ValueError(f"pattern must be a file name glob, not a path: {p}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be a positive integer or None, got {limit}")

    matched = sorted({
        m for p in patterns for m in glob.glob(os.path.join(glob.escape(input_dir), p))
    })
    if not matched:
        raise FileNotFoundError(f"No files matching {patterns_str(pattern)!r} in {input_dir!r}")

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
            f"No files matching {patterns_str(pattern)!r} in {input_dir!r} also match "
            f"--field-regex {field_regex!r}"
        )

    n_fields = len(files)
    limited: list[str] = []
    if limit is not None:
        files, limited = files[:limit], files[limit:]
    return Selection(files=files, skipped=skipped, limited=limited, n_fields=n_fields)


def default_compress_dir(input_dir: str, codec: str) -> str:
    return os.path.join(input_dir, f"{codec}-compressed")


def default_decompress_dir(input_dir: str) -> str:
    return os.path.join(input_dir, "decompressed")


def decompressed_path(compressed_path: str, output_dir: str) -> str:
    """foo.bin.zfp -> output_dir/foo.bin"""
    return os.path.join(output_dir, os.path.splitext(os.path.basename(compressed_path))[0])


def output_clashes(files: Sequence[str], output_dir: str) -> dict[str, list[str]]:
    """Output paths that more than one input would decompress to (foo.bin.zfp + foo.bin.sz3)."""
    by_out: dict[str, list[str]] = {}
    for p in files:
        by_out.setdefault(decompressed_path(p, output_dir), []).append(p)
    return {out: ins for out, ins in by_out.items() if len(ins) > 1}


def check_delete_allowed(codec: str, mode: str, ghost: Sequence[int]) -> None:
    """Raise ValueError unless deleting sources after compression is allowed for these settings."""
    if not has_absolute_bound(codec, mode):
        raise ValueError(
            f"--delete needs a mode with an absolute error bound to check against; "
            f"{codec} {mode} has none "
            f"(use {', '.join(m for m in available_modes(codec) if has_absolute_bound(codec, m))})"
        )
    if any(ghost):
        raise ValueError("--delete cannot be used with --ghost: the stripped ghost cells would be lost")


def _installed_codecs() -> list[str]:
    names = []
    for c in codec_names():
        try:
            get_codec(c)
            names.append(c)
        except CodecUnavailable:
            pass
    return names


# ---------------------------------------------------------------------------
# per-file workers (top level so multiprocessing can pickle them)
# ---------------------------------------------------------------------------


def _compress_one(args: tuple) -> dict:
    (in_path, out_path, shape, dtype, codec, mode, param, order, ghost, compute_error, delete) = args
    result = {
        "source_file": in_path,
        "compressed_file": out_path,
        "metadata_file": metadata_path_for(out_path),
        "original_bytes": None,
        "compressed_bytes": None,
        "compression_ratio": None,
        "max_abs_error": None,
        "field_std": None,
        "abs_bound": None,
        "source_deleted": False,
        "status": "ok",
        "error": None,
    }
    # keep going past a bad file; the caller records the failure
    try:
        before = os.stat(in_path)
        meta = compress_file(in_path, out_path, shape, dtype, codec, mode, param, order, ghost)
        result["field_std"], result["abs_bound"] = meta.field_std, meta.abs_bound
        result["original_bytes"] = os.path.getsize(in_path)
        result["compressed_bytes"] = os.path.getsize(out_path)
        result["compression_ratio"] = result["original_bytes"] / result["compressed_bytes"]
        if compute_error:
            import numpy as np
            orig = read_field(in_path, shape, dtype, order, ghost)
            with open(out_path, "rb") as f:
                dec = decompress_bytes(f.read(), meta)
            result["max_abs_error"] = float(np.abs(orig - dec).max())
        if delete:
            # `not <=` so that a NaN error also keeps the source
            if not result["max_abs_error"] <= meta.abs_bound:
                raise ValueError(
                    f"max_abs_error {result['max_abs_error']} exceeds the tolerance {meta.abs_bound}; source kept"
                )
            after = os.stat(in_path)
            if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                raise ValueError("source changed while it was being compressed; source kept")
            os.remove(in_path)
            result["source_deleted"] = True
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
        # never overwrite the raw file this was compressed from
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
    def n_deleted(self) -> int:
        return sum(1 for r in self.results if r.get("source_deleted"))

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
    codec: str,
    mode: str,
    param: float,
    pattern: str = DEFAULT_COMPRESS_PATTERN,
    n_workers: int = 1,
    manifest_path: Optional[str] = None,
    compute_error: bool = False,
    order: str = "F",
    ghost: tuple[int, int, int] = (0, 0, 0),
    field_regex: Optional[str] = DEFAULT_FIELD_REGEX,
    limit: Optional[int] = None,
    selection: Optional[Selection] = None,
    progress: Optional[Callable[[dict], None]] = None,
    log_dir: Optional[str] = None,
    delete: bool = False,
) -> BatchResult:
    """Compress the selected files in input_dir, continuing past failed files.

    output_dir defaults to <input_dir>/<codec>-compressed, log_dir to output_dir and
    manifest_path to <log_dir>/manifest.csv (appended to, one row per file as it
    finishes). Each run also writes <log_dir>/run_<timestamp>.txt (see RunLog).
    With delete, each source is removed once its compressed file, read back from
    disk, is within the error bound and the source is unchanged; this needs an
    absolute-bound mode and no ghost cells (check_delete_allowed) and implies
    compute_error. `progress`, if given, is called with each per-file result dict.
    """
    codec_version = get_codec(codec).version()  # fails early if not installed
    if delete:
        check_delete_allowed(codec, mode, ghost)
        compute_error = True
    if selection is None:
        selection = select_files(input_dir, pattern, field_regex, limit)
    if output_dir is None:
        output_dir = default_compress_dir(input_dir, codec)
    if log_dir is None:
        log_dir = output_dir
    if manifest_path is None:
        manifest_path = os.path.join(log_dir, "manifest.csv")
    # fail before writing anything if the manifest can't be appended to
    Manifest.check_header(manifest_path)
    os.makedirs(output_dir, exist_ok=True)

    log = RunLog(log_dir, "compress")
    log.header({
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "log_dir": os.path.abspath(log_dir),
        "pattern": pattern,
        "field_regex": field_regex or "none",
        "skipped": " ".join(selection.skipped) or "none",
        "limit": selection.limit_str(limit),
        "codec": codec,
        "mode": mode,
        "param": param,
        "dtype": dtype,
        "shape": " ".join(map(str, shape)),
        "order": order,
        "ghost": " ".join(map(str, ghost)),
        "workers": n_workers,
        "compute_error": compute_error,
        "delete_source": delete,
        "manifest": os.path.abspath(manifest_path),
        "n_files": len(selection.files),
    }, codecs=[codec])

    job_args = [
        (p, os.path.join(output_dir, os.path.basename(p) + extension(codec)),
         shape, dtype, codec, mode, param, order, ghost, compute_error, delete)
        for p in selection.files
    ]
    out = BatchResult(selection, output_dir, log.path, manifest_path)
    for r in _run_jobs(_compress_one, job_args, n_workers):
        out.results.append(r)
        log.row(os.path.basename(r["source_file"]), r["status"],
                r["original_bytes"], r["compressed_bytes"], r["error"], deleted=r["source_deleted"])
        Manifest.append_row(manifest_path, ManifestEntry(
            source_file=os.path.abspath(r["source_file"]),
            compressed_file=os.path.abspath(r["compressed_file"]),
            metadata_file=os.path.abspath(r["metadata_file"]),
            codec=codec,
            codec_version=codec_version,
            mode=mode,
            param=param,
            field_std=r["field_std"],
            abs_bound=r["abs_bound"],
            compression_ratio=r["compression_ratio"],
            max_abs_error=r["max_abs_error"],
            timestamp=ManifestEntry.now_utc(),
            status=r["status"],
            error=r["error"],
            run_id=log.run_id,
        ))
        if progress:
            progress(r)
    log.summary(len(out.results), out.failed, out.total_original, out.total_compressed,
                n_deleted=out.n_deleted if delete else None)
    return out


def batch_decompress(
    input_dir: str,
    output_dir: Optional[str] = None,
    pattern: Patterns = DEFAULT_DECOMPRESS_PATTERNS,
    n_workers: int = 1,
    field_regex: Optional[str] = DEFAULT_COMPRESSED_REGEX,
    limit: Optional[int] = None,
    selection: Optional[Selection] = None,
    progress: Optional[Callable[[dict], None]] = None,
    log_dir: Optional[str] = None,
) -> BatchResult:
    """Decompress the selected files, continuing past failed files.

    Each file's codec comes from its sidecar, so a directory may mix codecs.
    output_dir defaults to <input_dir>/decompressed; output names drop the codec
    extension. A file whose output would overwrite the original source (sidecar
    source_path) is refused and recorded as failed; if two inputs would write the
    same output, nothing runs and ValueError is raised.
    Each run writes <log_dir>/run_<timestamp>.txt (see RunLog); log_dir defaults
    to output_dir.
    """
    if selection is None:
        selection = select_files(input_dir, pattern, field_regex, limit)
    if output_dir is None:
        output_dir = default_decompress_dir(input_dir)
    clashes = output_clashes(selection.files, output_dir)
    if clashes:
        raise ValueError(
            "several inputs would decompress to the same file: "
            + "; ".join(f"{', '.join(map(os.path.basename, ins))} -> {os.path.basename(out)}"
                        for out, ins in clashes.items())
            + "; select one codec with --pattern (e.g. '*.zfp')"
        )
    os.makedirs(output_dir, exist_ok=True)

    log = RunLog(log_dir or output_dir, "decompress")
    log.header({
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "log_dir": os.path.abspath(log_dir or output_dir),
        "pattern": patterns_str(pattern),
        "field_regex": field_regex or "none",
        "skipped": " ".join(selection.skipped) or "none",
        "limit": selection.limit_str(limit),
        "workers": n_workers,
        "n_files": len(selection.files),
    }, codecs=_installed_codecs())

    job_args = [(p, decompressed_path(p, output_dir)) for p in selection.files]
    out = BatchResult(selection, output_dir, log.path)
    for r in _run_jobs(_decompress_one, job_args, n_workers):
        out.results.append(r)
        log.row(os.path.basename(r["source_file"]), r["status"],
                r["original_bytes"], r["compressed_bytes"], r["error"])
        if progress:
            progress(r)
    log.summary(len(out.results), out.failed, out.total_original, out.total_compressed)
    return out
