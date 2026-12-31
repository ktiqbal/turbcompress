"""Compression benchmark driven by a TOML config.

    [[dataset]]
    name = "dns"
    dir = "${TURB_DATA}"        # env vars expanded; relative paths are relative to the config file
    shape = [512, 256, 360]
    dtype = "float32"           # default float32
    order = "C"                 # default F
    pattern = "*_fld_*.bin"     # or files = ["a.bin", ...]; field_regex and limit as in batch-compress

    [[run]]
    codec = "sz3"
    mode = "abs"                # default: the codec's default mode; "std" works with every codec
    params = [1e-2, 1e-3]

Every file of every dataset is compressed with every run's params, in memory and
serially (so timings are not skewed by other work).
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import time
import tomllib
from dataclasses import dataclass, field
from typing import Callable, Optional

from .batch import DEFAULT_COMPRESS_PATTERN, DEFAULT_FIELD_REGEX, select_files
from .codecs import CodecUnavailable, check_mode, get_codec
from .io import expected_nbytes, read_raw_binary
from .metrics import basic_error_stats
from .pipeline import check_decompressed, resolve_mode
from .runlog import RunLog
from .viz import plot_ratio_vs_error

STAT_COLUMNS = [
    "max_abs_error", "rms_error", "mean_abs_error", "max_rel_error",
    "value_range", "max_abs_error_over_range", "psnr_db",
]
COLUMNS = [
    "dataset", "file", "codec", "codec_version", "mode", "param", "field_std", "abs_bound",
    "original_bytes", "compressed_bytes", "compression_ratio", "bits_per_value",
    *STAT_COLUMNS,
    "compress_mb_s", "decompress_mb_s", "status", "error",
]

_DATASET_KEYS = {"name", "dir", "shape", "dtype", "order", "files", "pattern", "field_regex", "limit"}
_RUN_KEYS = {"codec", "mode", "params"}


class ConfigError(ValueError):
    pass


@dataclass
class Dataset:
    name: str
    dir: str
    shape: tuple[int, ...]
    dtype: str
    order: str
    files: list[str]


@dataclass
class Run:
    codec: str
    mode: str
    params: list[float]


@dataclass
class Config:
    path: str
    datasets: list[Dataset]
    runs: list[Run]

    @property
    def n_points(self) -> int:
        return sum(len(d.files) for d in self.datasets) * sum(len(r.params) for r in self.runs)


def load_config(path: str) -> Config:
    """Parse and fully validate a config: codecs installed, modes valid, files present
    with the size their shape and dtype imply. Raises ConfigError before any work."""
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e

    _check_keys(raw, {"dataset", "run"}, "config")
    base = os.path.dirname(os.path.abspath(path))
    datasets = [_dataset(d, base, i) for i, d in enumerate(_tables(raw, "dataset"))]
    names = [d.name for d in datasets]
    for n in names:
        if names.count(n) > 1:
            raise ConfigError(f"duplicate dataset name {n!r}")
    runs = [_run(r, i) for i, r in enumerate(_tables(raw, "run"))]
    return Config(os.path.abspath(path), datasets, runs)


def _tables(raw: dict, key: str) -> list[dict]:
    tables = raw.get(key)
    if not tables or not isinstance(tables, list):
        raise ConfigError(f"config has no [[{key}]] tables")
    return tables


def _check_keys(table: dict, allowed: set[str], where: str, required: tuple[str, ...] = ()) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}")
    missing = [k for k in required if k not in table]
    if missing:
        raise ConfigError(f"{where}: missing key(s) {', '.join(missing)}")


def _expand_dir(value: str, base: str, where: str) -> str:
    expanded = os.path.expanduser(os.path.expandvars(value))
    unset = re.search(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", expanded)
    if unset:
        raise ConfigError(f"{where}: environment variable {unset.group(1)} in dir {value!r} is not set")
    path = os.path.normpath(os.path.join(base, expanded))
    if not os.path.isdir(path):
        raise ConfigError(f"{where}: dir {path} does not exist")
    return path


def _dataset(d: dict, base: str, i: int) -> Dataset:
    where = f"[[dataset]] #{i + 1}"
    _check_keys(d, _DATASET_KEYS, where, ("name", "dir", "shape"))
    where = f"dataset {d['name']!r}"

    shape = d["shape"]
    if (not isinstance(shape, list) or not 1 <= len(shape) <= 4
            or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in shape)):
        raise ConfigError(f"{where}: shape must be 1 to 4 positive integers, got {shape!r}")
    shape = tuple(shape)
    dtype = d.get("dtype", "float32")
    if dtype not in ("float32", "float64"):
        raise ConfigError(f"{where}: dtype must be float32 or float64, got {dtype!r}")
    order = d.get("order", "F")
    if order not in ("C", "F"):
        raise ConfigError(f"{where}: order must be C or F, got {order!r}")

    directory = _expand_dir(d["dir"], base, where)
    if "files" in d:
        clash = sorted({"pattern", "field_regex", "limit"} & set(d))
        if clash:
            raise ConfigError(f"{where}: files cannot be combined with {', '.join(clash)}")
        files = [os.path.join(directory, f) for f in d["files"]]
        for f in files:
            if not os.path.isfile(f):
                raise ConfigError(f"{where}: file {f} does not exist")
    else:
        try:
            sel = select_files(directory, d.get("pattern", DEFAULT_COMPRESS_PATTERN),
                               d.get("field_regex", DEFAULT_FIELD_REGEX), d.get("limit"))
        except (FileNotFoundError, ValueError) as e:
            raise ConfigError(f"{where}: {e}") from e
        files = sel.files

    want = expected_nbytes(shape, dtype)
    for f in files:
        size = os.path.getsize(f)
        if size != want:
            raise ConfigError(
                f"{where}: {os.path.basename(f)} has size {size:,} bytes, "
                f"but shape {shape} {dtype} needs {want:,}"
            )
    return Dataset(d["name"], directory, shape, dtype, order, files)


def _run(r: dict, i: int) -> Run:
    where = f"[[run]] #{i + 1}"
    _check_keys(r, _RUN_KEYS, where, ("codec", "params"))
    try:
        codec = get_codec(r["codec"])
        mode = r.get("mode", codec.DEFAULT_MODE)
        check_mode(r["codec"], mode)
    except (CodecUnavailable, ValueError) as e:
        raise ConfigError(f"{where}: {e}") from e
    params = r["params"]
    if (not isinstance(params, list) or not params
            or not all(isinstance(p, (int, float)) and not isinstance(p, bool) for p in params)):
        raise ConfigError(f"{where}: params must be a non-empty list of numbers, got {params!r}")
    return Run(r["codec"], mode, [float(p) for p in params])


@dataclass
class BenchmarkResult:
    out_dir: str
    csv_path: str
    log_path: str
    plot_path: str
    rows: list[dict] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return sum(r["status"] != "ok" for r in self.rows)


def _point(array, nbytes: int, codec_name: str, mode: str, param: float) -> dict:
    codec = get_codec(codec_name)
    resolved = resolve_mode(array, codec_name, mode, param)  # not timed: timings are the codec's
    t0 = time.perf_counter()
    data = codec.compress(array, resolved.mode, resolved.param)
    t1 = time.perf_counter()
    rec = codec.decompress(data, array.shape, str(array.dtype))
    t2 = time.perf_counter()
    check_decompressed(rec, array.shape, str(array.dtype))
    ratio = nbytes / len(data)
    return {
        "field_std": resolved.field_std,
        "abs_bound": resolved.abs_bound,
        "compressed_bytes": len(data),
        "compression_ratio": ratio,
        "bits_per_value": 8 * array.dtype.itemsize / ratio,
        **basic_error_stats(array, rec),
        "compress_mb_s": nbytes / 1e6 / max(t1 - t0, 1e-9),
        "decompress_mb_s": nbytes / 1e6 / max(t2 - t1, 1e-9),
    }


def run_benchmark(
    config: Config,
    out_dir: str,
    progress: Optional[Callable[[dict], None]] = None,
) -> BenchmarkResult:
    """Run every point of config, writing out_dir/results.csv (one row appended per
    point, so an interrupted run keeps what it finished), a copy of the config, a run
    log and ratio_vs_error.png. A failing point is recorded and the run continues."""
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise FileExistsError(f"output dir {out_dir} is not empty; choose another --out")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(config.path, os.path.join(out_dir, os.path.basename(config.path)))

    codecs = list(dict.fromkeys(r.codec for r in config.runs))
    versions = {c: get_codec(c).version() for c in codecs}
    log = RunLog(out_dir, "benchmark")
    log.header({
        "config": config.path,
        "output_dir": os.path.abspath(out_dir),
        "datasets": " ".join(f"{d.name}({len(d.files)} files)" for d in config.datasets),
        "runs": " ".join(f"{r.codec}:{r.mode}x{len(r.params)}" for r in config.runs),
        "n_points": config.n_points,
    }, codecs=codecs)

    res = BenchmarkResult(out_dir, os.path.join(out_dir, "results.csv"), log.path,
                          os.path.join(out_dir, "ratio_vs_error.png"))
    with open(res.csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writeheader()

    total_orig = total_comp = 0
    for ds in config.datasets:
        for path in ds.files:
            array = read_raw_binary(path, ds.shape, ds.dtype, ds.order)
            nbytes = array.nbytes
            for run in config.runs:
                for param in run.params:
                    row = {"dataset": ds.name, "file": os.path.basename(path), "codec": run.codec,
                           "codec_version": versions[run.codec], "mode": run.mode, "param": param,
                           "original_bytes": nbytes, "status": "ok", "error": None}
                    try:
                        row.update(_point(array, nbytes, run.codec, run.mode, param))
                        total_orig += nbytes
                        total_comp += row["compressed_bytes"]
                    except Exception as e:
                        row["status"] = "failed"
                        row["error"] = f"{type(e).__name__}: {e}"
                    with open(res.csv_path, "a", newline="") as f:
                        csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
                    res.rows.append(row)
                    log.row(f"{ds.name}/{row['file']}:{run.codec}:{run.mode}:{param}", row["status"],
                            nbytes, row.get("compressed_bytes"), row["error"])
                    if progress:
                        progress(row)

    plot_ratio_vs_error(res.rows, [d.name for d in config.datasets], res.plot_path)
    failed = [f"{r['dataset']}/{r['file']}:{r['codec']}:{r['mode']}:{r['param']}"
              for r in res.rows if r["status"] != "ok"]
    log.summary(len(res.rows), failed, total_orig, total_comp)
    return res
