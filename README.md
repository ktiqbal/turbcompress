# turbcompress

Benchmark lossy compressors on raw binary turbulent-flow fields (bubbly turbulence DNS output).
One package and CLI, `turbcompress`, drives every codec through the same file I/O, file
selection, error metrics and provenance logging, so results are comparable across codecs.

Codecs: [zfp](https://github.com/LLNL/zfp) (via `zfpy`) and [SZ3](https://github.com/szcompressor/SZ3) (via `pysz`).

## Install

Needs Python >= 3.11. Everything is installed into a `.venv/` inside the clone (git-ignored).

```bash
git clone <repo-url> algorithms && cd algorithms
python3 -m venv .venv
.venv/bin/pip install -e ".[all,dev]"     # or ".[zfp]" / ".[sz3]" for one codec
.venv/bin/python -m pytest -q             # ~3 s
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
  `float32`) and `--order` (`F` by default, matching the DNS output; pass `--order C` for
  C-ordered files, or they are read scrambled without any error).
- Field files are named like `vex_fld_0037129.bin`. Batch commands and benchmarks only pick names
  matching `--field-regex` (default `^[A-Za-z0-9]+_fld_[0-9]+\.bin$`), so solver files such as
  `grid.bin` or `fld_u.bin` are never touched by a broad glob.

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
$tc batch-compress $DATA --codec zfp --shape 512 256 360 --order F --param 1e-3 --limit all --dry-run
$tc batch-compress $DATA --codec zfp --shape 512 256 360 --order F --param 1e-3 --limit all --compute-error --workers 8

# decompress (each file's codec, shape and order come from its sidecar)
$tc batch-decompress $DATA/zfp-compressed --limit all

# single files
$tc compress $DATA/vex_fld_0037129.bin out.bin.sz3 --codec sz3 --mode rel --param 1e-4 --shape 512 256 360 --order F
$tc decompress out.bin.sz3 rec.bin
$tc info out.bin.sz3
$tc verify $DATA/vex_fld_0037129.bin --codec sz3 --param 1e-3 --threshold 1e-3 --shape 512 256 360 --order F
$tc sweep  $DATA/vex_fld_0037129.bin --codec zfp --mode fixed_rate --values 4 --values 8 --values 16 --shape 512 256 360 --order F --out sweep.csv
```

Batch commands process only the first 3 files unless given `--limit N` or `--limit all`.

Outputs:
- `foo.bin.zfp` / `foo.bin.sz3` plus a sidecar `foo.bin.<ext>.meta.json` (shape, dtype, order,
  codec, codec version, mode, param, source checksum and path). Decompression needs the sidecar.
- Default output dirs: `INPUT_DIR/<codec>-compressed/` and `INPUT_DIR/decompressed/`.
- Each batch run writes `OUTPUT_DIR/run_<timestamp>.txt` (settings, versions, one line per file,
  summary; a log without a final `status:` line was interrupted). batch-compress also appends to
  `OUTPUT_DIR/manifest.csv`, linked to the log by `run_id`.
- batch-decompress refuses to overwrite the original source file, and refuses to run if two inputs
  (e.g. `foo.bin.zfp` and `foo.bin.sz3`) would write the same output; pick one with `--pattern '*.zfp'`.

## Benchmarks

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
shape = [512, 256, 360]
dtype = "float32"               # default float32
order = "C"                     # default F
files = ["vex_fld_0037129.bin"] # or pattern / field_regex / limit, as in batch-compress

[[run]]
codec = "sz3"
mode = "abs"                    # default: the codec's default mode
params = [1e-2, 1e-3, 1e-4]
```

Every file is compressed with every run's params, in memory and one point at a time (so timings
are clean). The whole config is checked first (unknown keys, codecs installed, valid modes, file
sizes match shape and dtype). The output directory gets:

- `results.csv`: one row per point, appended as it finishes: compressed bytes, ratio, bits per
  value, `max_abs_error`, `rms_error`, `max_abs_error_over_range`, `psnr_db`, compress/decompress
  MB/s, status. A failed point is recorded and the run continues.
- `ratio_vs_error.png`: max error / value range against ratio, a panel per dataset, a line per codec + mode.
- a copy of the config and a `run_<timestamp>.txt` log with host, versions and command.

Configs: `dns_test.toml` (one snapshot of pre/vex/vey/vez from the DNS test set) and
`structure_vs_chaos.toml` (a smooth k^-5/3 field against a chaotic logistic-map field; needs the demo data).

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
