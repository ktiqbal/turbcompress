# turbcompress

Run lossy compressors on raw binary fields from turbulent DNS. One package and CLI,
`turbcompress`, drives every codec through the same file I/O, file selection, error metrics and
provenance logging, so results from different codecs are comparable.

It compresses and decompresses fields, reports pointwise reconstruction error, ratio and speed,
and can sweep codec parameters over a set of files. For a velocity field stored in one file,
`verify --check-spectrum` also compares divergence, vorticity and the energy spectrum before and
after compression.

Codecs: [zfp](https://github.com/LLNL/zfp) (via `zfpy`) and [SZ3](https://github.com/szcompressor/SZ3) (via `pysz`).

## Install

Needs Python >= 3.11. `setup.sh` installs everything into a `.venv/` inside the clone and copies
the example driver scripts from `scripts/` into `run/` (both git-ignored). It is safe to re-run;
it never overwrites files already in `run/`.

```bash
git clone <repo-url> algorithms && cd algorithms
bash setup.sh                             # or `bash setup.sh zfp` / `bash setup.sh sz3` for one codec
.venv/bin/python -m pytest -q             # a few seconds
bash demo/run_demo.sh                     # optional end-to-end check on synthetic data
```

A codec whose library is not installed only fails when it is used, with the `pip install` line to fix it.
`zfpy` and `pysz` ship prebuilt wheels for common Linux and macOS setups; elsewhere pip may need
a compiler to build them.

Dependency versions are lower bounds, not pinned, so two installs can get different codec versions
and slightly different results. Every sidecar and run log records the codec version used; to
reproduce someone's numbers exactly, install the same versions.

## Data assumptions

- Headerless raw binary, one field per file; you give `--shape` (1-4 ints), `--dtype` (default
  `float32`) and `--order` (default `F`, as Fortran solvers write; pass `--order C` for
  C-ordered files, or they are read scrambled without any error).
- By default, batch commands and pattern-based benchmark datasets only pick file names of the form
  `<name>_fld_<digits>.bin` (e.g. `u_fld_0001000.bin`), via `--field-regex` (default
  `^[A-Za-z0-9]+_fld_[0-9]+\.bin$`), so other files in the directory (grids, restarts) are never
  touched by a broad glob. For a different naming scheme pass your own `--pattern` and
  `--field-regex` (or `--field-regex none`).
- Optional `--ghost GX GY GZ` (`compress` and `batch-compress` only) strips that many cells from
  each end of the first three axes before compression. Single-file `decompress --restore-ghost` pads
  them back with zeros (their values are not kept); `batch-decompress` writes the stripped shape.
  `verify`, `sweep` and `benchmark` do not strip ghost cells.

## Codecs and modes

| codec | `--mode` | `--param` means | larger param gives |
|---|---|---|---|
| zfp | `fixed_accuracy` (default) | absolute error tolerance | more error |
| zfp | `fixed_rate` | bits per value | less error |
| zfp | `fixed_precision` | bit planes kept | less error |
| sz3 | `abs` (default) | absolute error bound | more error |
| sz3 | `rel` | error bound as a fraction of the value range | more error |
| sz3 | `psnr` | minimum PSNR in dB | less error |
| sz3 | `l2norm` | bound on the L2 norm of the error | more error |

The same nominal bound is not the same achieved error: zfp `fixed_accuracy` usually lands well
under its tolerance, SZ3 `abs` close to it. Compare codecs on the achieved error
(`max_abs_error`, `max_abs_error_over_range`, `psnr_db`), not on `--param`.

## CLI

```bash
tc=.venv/bin/turbcompress
DATA=/path/to/run/data

# preview which files would be compressed, then compress all of them
$tc batch-compress $DATA --codec zfp --shape 256 256 256 --param 1e-3 --limit all --dry-run
$tc batch-compress $DATA --codec zfp --shape 256 256 256 --param 1e-3 --limit all --compute-error --workers 8

# compress in place, logs elsewhere, deleting each source once its .zfp passes the check
$tc batch-compress $DATA $DATA --codec zfp --shape 256 256 256 --param 1e-3 --limit all --log-dir logs/run1 --delete

# decompress (each file's codec, shape and order come from its sidecar)
$tc batch-decompress $DATA/zfp-compressed --limit all

# single files
$tc compress $DATA/u_fld_0001000.bin out.bin.sz3 --codec sz3 --mode rel --param 1e-4 --shape 256 256 256
$tc decompress out.bin.sz3 rec.bin
$tc info out.bin.sz3
$tc verify $DATA/u_fld_0001000.bin --codec sz3 --param 1e-3 --threshold 1e-3 --shape 256 256 256
$tc sweep  $DATA/u_fld_0001000.bin --codec zfp --mode fixed_rate --values 4 --values 8 --values 16 --shape 256 256 256 --out sweep.csv
```

Batch commands process only the first 3 files unless given `--limit N` or `--limit all`.
`--log-dir DIR` (batch-compress, batch-decompress) puts the run log, and batch-compress's default
manifest, in DIR instead of OUTPUT_DIR; OUTPUT_DIR may be INPUT_DIR itself.

`batch-compress --delete` removes each source file after its compressed file is read back from
disk and decompresses within `--param`, and only if the source did not change during the run
(writes are fsynced first). It needs a mode with an absolute bound (zfp `fixed_accuracy`, SZ3
`abs`), refuses `--ghost` (the stripped cells would be lost) and implies `--compute-error`. A
file that fails the check keeps its source and counts as failed (exit 1); the run log marks each
deleted source with `ok deleted`. Try a directory without `--delete` and check it first: the
deletion cannot be undone.
`verify` exits 1 if `max_abs_error` exceeds `--threshold`.

`verify --check-spectrum --dx DX DY DZ` also compares the original and reconstructed field's
divergence and vorticity (central differences with spacing `--dx`; max and rms error) and
shell-averaged energy spectrum E(k) (max and mean relative error per shell, plus both spectra).
It needs the file to hold a whole velocity field, shape `3 NX NY NZ` or `NX NY NZ 3`, and fails on
single-component files. The spectrum assumes a periodic box and uses integer grid wavenumbers
(`--dx` does not enter it); shells holding only FFT round-off are left out of the relative error.
The results are only printed with `--json`.

Outputs:
- `foo.bin.zfp` / `foo.bin.sz3` plus a sidecar `foo.bin.<ext>.meta.json` (shape, dtype, order,
  codec, codec version, mode, param, ghost cells, source checksum and path). Decompression needs
  the sidecar.
- Default output dirs: `INPUT_DIR/<codec>-compressed/` and `INPUT_DIR/decompressed/`.
- Each batch run writes `LOG_DIR/run_<timestamp>.txt` (settings, versions, one line per file,
  summary; a log without a final `status:` line was interrupted). batch-compress also appends to
  `LOG_DIR/manifest.csv`, linked to the log by `run_id`; `--compute-error` adds each file's
  `max_abs_error` to it.
- batch-decompress refuses to overwrite the original source file, and refuses to run if two inputs
  (e.g. `foo.bin.zfp` and `foo.bin.sz3`) would write the same output; pick one with `--pattern '*.zfp'`.

`scripts/batch_zfp.sh` and `scripts/batch_unzfp.sh` are example drivers that wrap batch-compress /
batch-decompress with zfp settings fixed at the top of each script (shape, mode, param, workers).
Edit and run the copies in `run/` (e.g. `run/batch_zfp.sh DATA_DIR OUT_DIR --dry-run`), so
`scripts/` stays unmodified.

## Parameter sweeps over many files (`benchmark`)

```bash
export TURB_DATA=/path/to/run/data
$tc benchmark benchmarks/configs/dns_test.toml --dry-run    # check config and files, run nothing
$tc benchmark benchmarks/configs/dns_test.toml              # -> benchmarks/results/dns_test-<timestamp>/
```

A config is TOML with one or more datasets and runs:

```toml
[[dataset]]
name = "dns"
dir = "${TURB_DATA}"            # env vars expanded; relative paths are relative to this file
shape = [256, 256, 256]
dtype = "float32"               # float32 (default) or float64
order = "F"                     # default F
files = ["u_fld_0001000.bin"]   # or pattern / field_regex / limit as in batch-compress (no default limit)

[[run]]
codec = "sz3"
mode = "abs"                    # default: the codec's default mode
params = [1e-2, 1e-3, 1e-4]
```

Every file is compressed with every run's params, in memory and one point at a time (so timings
are clean). The whole config is checked first (unknown keys, codecs installed, valid modes, file
sizes match shape and dtype). An explicit `files` list is taken as given, without `field_regex`.
The output directory (`--out`, default `benchmarks/results/<config name>-<timestamp>/`) must be
empty or new, and gets:

- `results.csv`: one row per point, appended as it finishes: codec version, original and
  compressed bytes, ratio, bits per value, `max_abs_error`, `rms_error`, `mean_abs_error`,
  `max_rel_error`, `value_range`, `max_abs_error_over_range`, `psnr_db`, compress/decompress MB/s,
  status and error. A failed point is recorded and the run continues; the exit code is then 1.
- `ratio_vs_error.png`: max error / value range against ratio, a panel per dataset, a line per codec + mode.
- a copy of the config and a `run_<timestamp>.txt` log with host, versions and command.

Configs: `dns_test.toml` (DNS fields under `${TURB_DATA}`; edit `shape` and `files` for your
data) and `structure_vs_chaos.toml`
(a smooth k^-5/3 field against a chaotic logistic-map field; needs the demo data).

## Demo

```bash
bash demo/run_demo.sh
```

Generates synthetic 64^3 fields in `demo/data/`, round-trips them through each codec with the batch
commands into `demo/out/<codec>/`, and runs `structure_vs_chaos.toml` into `demo/out/benchmark/`.

## Adding a codec

1. Add `src/turbcompress/codecs/<name>.py` exposing `MODES`, `DEFAULT_MODE`,
   `compress(array, mode, param) -> bytes`, `decompress(data, shape, dtype) -> ndarray`,
   `version() -> str` and `error_grows_with_param(mode) -> bool` (see `zfp.py`, `sz3.py`).
   `decompress` should check the shape against the stream if the format records it.
2. Register its file extension in `_EXTENSIONS` in `codecs/__init__.py`.
3. Add an install extra in `pyproject.toml`, a `CodecCase` in `tests/conftest.py` (the shared
   tests then run against it), mode help in `cli.py`, and a row in the table above.
