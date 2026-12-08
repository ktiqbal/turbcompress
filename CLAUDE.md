# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Coding guidelines

- Don't write comments unless they're absolutely necessary to explain genuinely non-obvious logic (in which case, keep them concise and clear), or a TODO/FIXME with a concrete reason. Don't write comments that just restate what the code does — that's AI slop, and it's a DRY violation: it's now a second place to update when the logic changes.
- Don't assume existing code is correct or well-structured — call out bad patterns and propose better ones rather than copying them forward.
- Prefer readable, intuitive code over clever abstractions. No speculative flexibility/configurability that wasn't asked for.
- When adding a feature or fixing a bug, add tests that actually fail if the behavior regresses — not tests that only exercise structure or pad coverage.
- Keep commit messages concise: a brief one-line summary, then one paragraph (max) on the additions.
- Never put a Claude Code session id/link (e.g. a `Claude-Session:` trailer) in a commit message or PR description — strip it if the harness auto-appends one. A `Co-Authored-By: Claude ...` trailer is fine to keep.

## Think before coding

Don't assume, don't hide confusion, surface tradeoffs. Before implementing:

- State your assumptions explicitly. If uncertain, ask.
- If multiple reasonable interpretations exist, present them — don't pick one silently.
- If a simpler approach exists than the one implied by the request, say so.
- If something is unclear, stop and name what's confusing rather than guessing.

## Overview

`turbcompress` (CLI: `turbcompress`) runs lossy compressors (zfp via `zfpy`, SZ3 via `pysz`) on headerless raw binary fields from turbulent DNS (e.g. float32, Fortran order, 512x256x360). It is the compression layer only, not a full benchmarking suite. All codecs share one path for file I/O, file selection, error metrics and provenance, so results are comparable. `README.md` is the user-facing guide. `archive/` (git-ignored) holds the old separate `zfp_toolbox` and `sz3_toolbox` this was merged from; it is reference only.

## Environment and commands

The venv is `.venv/` at the repo root (package installed editable with all extras). Always call venv binaries by path; never install outside `.venv`.

```bash
.venv/bin/python -m pytest -q                                   # all tests (a few seconds)
.venv/bin/python -m pytest tests/test_batch.py -q               # one file
.venv/bin/python -m pytest "tests/test_pipeline.py::test_compress_file_writes_meta[sz3]" -q   # one test, one codec
.venv/bin/pip install -e ".[all,dev]"                           # reinstall after pyproject changes
bash setup.sh                    # create .venv, install editable, copy missing scripts/*.sh into run/
.venv/bin/turbcompress --help    # compress, decompress, verify, sweep, batch-compress, batch-decompress, info, benchmark
bash demo/run_demo.sh            # end-to-end smoke run on synthetic data (writes demo/data, demo/out)
```

`scripts/` holds tracked example driver scripts; users edit and run the untracked copies in `run/` (git-ignored). Change the examples in `scripts/`, never in `run/`. No linter/formatter is configured. Real DNS data lives outside the repo (`dns_test.toml` reads `${TURB_DATA}`); do not run compression on it unless asked -- use `--dry-run`.

## Architecture

Internal dependencies: leaves are `codecs`, `io`, `metrics`, `manifest`, `viz`; `metadata` -> `io`; `runlog` -> `codecs`; `pipeline` -> `codecs`, `io`, `metadata`; `sweep`, `verify` -> `pipeline`, `metrics`; `batch` -> `pipeline`, `manifest`, `runlog`; `benchmark` -> `batch` (file selection), `pipeline`, `metrics`, `runlog`, `viz`; `cli` on top.

- **Codecs** (`codecs/`): one module per codec exposing `MODES`, `DEFAULT_MODE`, `ABSOLUTE_BOUND_MODES` (modes whose param is a guaranteed max absolute error; `has_absolute_bound` checks it), `compress(array, mode, param) -> bytes`, `decompress(data, shape, dtype)`, `version()`, `error_grows_with_param(mode)`. `codecs/__init__.py` maps codec name -> file extension (`_EXTENSIONS`) and imports modules lazily (`get_codec`), so a missing library raises `CodecUnavailable` with an install hint only when that codec is used, and `batch` can build its default patterns/regex without importing any codec library. `check_mode` validates a mode for a codec.
  - zfp: `reversible` is not in `MODES` (so the CLI and benchmark configs reject it); `compress` called with it directly raises `NotImplementedError` (zfpy 1.0.1 lacks it) -- never fall back to a lossy mode. Shape/dtype come from the zfp header.
  - sz3: pysz needs shape and dtype to decompress and reshapes to whatever it is given, so `decompress` checks the shape recorded in the stream (`cfg.dims`) against the sidecar.
- **pipeline.py**: `compress_file` / `decompress_file` (codec taken from the sidecar), `decompress_bytes`, `roundtrip` (in memory), `read_field` (read + ghost strip), `check_decompressed`.
- **Sidecar metadata** (`metadata.py`): every `foo.bin.<ext>` has `foo.bin.<ext>.meta.json` (`FieldMetadata`: shape, dtype, order, codec, codec_version, mode, param, source sha256 + absolute path, ghost cells, plus an optional `notes` that only `info` displays and nothing writes). Decompression reads everything from it, never from the user (`decompress --meta` only picks which sidecar). `from_json` rejects any sidecar with unknown keys or no `codec`, which is how old-toolbox sidecars are caught. `shape` is the post-ghost-strip shape.
- **Raw I/O** (`io.py`): `np.fromfile` + reshape with `order`; size mismatch raises. All writes (data, sidecars) go through `atomic_write_bytes`: temp file + fsync + `os.replace` + directory fsync, so interrupted writes never leave truncated files and a written file survives a crash (which `--delete` relies on) -- keep that pattern.
- **Ghost cells**: `--ghost GX GY GZ` (compress, batch-compress only) strips cells from each end of the first three axes before compression; `--compute-error` compares against the stripped field. Only single-file `decompress --restore-ghost` re-pads (with zeros; values are not recovered); batch-decompress writes the stripped shape. verify, sweep and benchmark have no ghost handling.
- **Batch** (`batch.py`):
  - `select_files`: glob one or more patterns, then filter by `--field-regex` (default `^[A-Za-z0-9]+_fld_[0-9]+\.bin$`) so non-field solver files (`grid.bin`, restart `fld_u.bin`) are never touched; then `--limit` in name order. CLI default limit is 3 (`--limit all` for everything); `--dry-run` previews without writing.
  - Per-file workers `_compress_one` / `_decompress_one` are top-level and take the codec *name* (picklable for `multiprocessing.Pool`, `--workers N`), catch all exceptions and return a result dict with `status`/`error`; runs continue past failures and the CLI exits 1 if any failed.
  - Default output dirs: `<input>/<codec>-compressed`, `<input>/decompressed`; the output dir may be the input dir. `log_dir` (`--log-dir`) defaults to the output dir and holds the run log and the default manifest. `batch_decompress` takes each file's codec from its sidecar, refuses to overwrite the source recorded in the sidecar, and raises before writing anything if two inputs map to one output (`output_clashes`).
  - `--delete` (batch-compress only): `check_delete_allowed` rejects modes without an absolute bound and non-zero ghost cells before anything is written, and delete forces `compute_error`. `_compress_one` removes the source only if the `.zfp` read back from disk has `max_abs_error <= param` (NaN fails) and the source's size/mtime are unchanged since before compression; otherwise the file is `failed` and the source kept. The run log row ends `ok deleted`, the summary has `sources_deleted:`; the manifest layout is unchanged.
- **Provenance**: each batch run writes `LOG_DIR/run_<YYYYmmdd-HHMMSS>.txt` (`RunLog`, appended + flushed per file; a log lacking the final `status:` line was interrupted; the versions line names the codec used for compress, every installed codec for decompress). Compress runs append to `manifest.csv` (`Manifest.append_row`), linked by `run_id`. `Manifest.check_header` refuses to append to a manifest with a different column layout; there are no fallbacks for old layouts.
- **Benchmark** (`benchmark.py`): `load_config` parses a TOML config (`[[dataset]]` + `[[run]]`, see the module docstring) and validates all of it -- unknown keys, codecs, modes, env vars, dtype (float32/float64 only), file sizes -- raising `ConfigError` before any work. A `pattern` dataset uses `select_files` with no default limit; an explicit `files` list skips `field_regex`. `run_benchmark` reads each file once and runs every param serially in memory, timing compress/decompress; `results.csv` is appended per point; a failing point is recorded and the run continues; ends with `viz.plot_ratio_vs_error`. Refuses a non-empty output dir.
- **CLI** (`cli.py`, click): `--codec` is required on compress, verify, sweep, batch-compress; `--mode` defaults to the codec's default and is validated (`_resolve_mode` -> exit 2). `ShapeCommand` lets `--shape` take 1-4 space-separated ints (`--shape 512 256 360`); `512,256,360` and `512x256x360` also work. `--dtype` defaults to float32. `cli` imports only `batch` constants, `codecs`, `metadata` and `pipeline` at module level; verify, sweep, batch and benchmark code is imported inside each command.
- **Metrics** (`metrics.py`): `basic_error_stats` (max/rms/mean abs error, max rel error, value range, max error / range, PSNR), used by verify, sweep, benchmark. Turbulence checks on `(3,nx,ny,nz)` or `(nx,ny,nz,3)` velocity arrays: `divergence` and `vorticity` (`np.gradient` central differences with spacing `dx`), `energy_spectrum` (shell-averaged 3D E(k) via FFT; assumes a periodic box, integer grid wavenumbers, ignores `dx`), and `spectrum_comparison_report` (divergence/vorticity max+rms error, both spectra, max/mean relative spectrum error over shells above `_SPECTRUM_ROUNDOFF_FLOOR`). Only `verify --check-spectrum --dx` uses them, so they need the raw file itself to hold a 4D velocity triplet and fail on one-component-per-file DNS output; the CLI prints the report only with `--json`.
- **Sweep** (`sweep.py`): `sweep_params` / `sweep_to_csv` back the `sweep` command. `suggest_param_for_target_error` (bisection for the loosest param meeting a max-error target) is library-only, not exposed in the CLI, and is the only user of `error_grows_with_param`.

## Tests

`tests/conftest.py` has a `codec` fixture parametrised over `CodecCase`s (zfp `fixed_accuracy`, sz3 `abs`); tests that take it run once per codec and skip a codec whose library is missing. Use it for any behaviour that should hold for every codec. Mutation-check new tests (break the code, confirm a test fails); clear `__pycache__` and run with `-B -p no:cacheprovider` when doing so, or stale bytecode can hide the mutation.
