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
| any | `std` | kappa_eps: absolute error bound = kappa_eps * std(field) | more error |

The same nominal bound is not the same achieved error: zfp `fixed_accuracy` usually lands well
under its tolerance, SZ3 `abs` close to it. Compare codecs on the achieved error
(`max_abs_error`, `max_abs_error_over_range`, `psnr_db`), not on `--param`.

### Bound scaled by the field's standard deviation (`std`)

`--mode std --param KAPPA` compresses with the absolute error bound `KAPPA * std(field)`, so one
setting (typically 1e-3 or 1e-4) suits velocities and pressure of different amplitudes. It works
with every codec that has an absolute mode (it calls zfp `fixed_accuracy` or SZ3 `abs`) and
wherever a mode is accepted: the CLI, `[[run]]` tables of a benchmark config, and the Python API.

```bash
$tc batch-compress $DATA --codec sz3 --mode std --param 1e-3 --shape 512 256 360 --limit all --compute-error
```

```python
from turbcompress.pipeline import compress_array, roundtrip
meta = compress_array(p, "p.bin.zfp", "zfp", "std", 1e-3)       # meta.field_std, meta.abs_bound
data, rec, resolved = roundtrip(p, "sz3", "std", 1e-3)          # in memory; resolved.abs_bound
```

- The std is taken over all points of the array being compressed (after `--ghost` stripping), with
  no weighting for a stretched grid. Each file uses its own std, so the bound differs slightly
  between snapshots.
- For streamwise velocity in a channel the std includes the variation of the mean profile, so the
  bound is looser relative to u_rms than for v and w.
- `field_std` and the resulting `abs_bound` are recorded in the sidecar, the manifest, and the
  sweep and benchmark CSVs.
- A constant field (std = 0) is compressed with the absolute bound 1e-12, and its sidecar `notes`
  says so. A field with NaN or Inf is an error.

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
disk and decompresses within the absolute error bound, and only if the source did not change during the run
(writes are fsynced first). It needs a mode with an absolute bound (`std`, zfp
`fixed_accuracy`, SZ3 `abs`), refuses `--ghost` (the stripped cells would be lost) and implies `--compute-error`. A
file that fails the check keeps its source and counts as failed (exit 1); the run log marks each
deleted source with `ok deleted`. Try a directory without `--delete` and check it first: the
deletion cannot be undone.
`verify` exits 1 if `max_abs_error` exceeds `--threshold` (default: the absolute error bound; required
for modes without one).

`verify --check-spectrum --dx DX DY DZ` also compares the original and reconstructed field's
divergence and vorticity (central differences with spacing `--dx`; max and rms error) and
shell-averaged energy spectrum E(k) (max and mean relative error per shell, plus both spectra).
It needs the file to hold a whole velocity field, shape `3 NX NY NZ` or `NX NY NZ 3`, and fails on
single-component files. The spectrum assumes a periodic box and uses integer grid wavenumbers
(`--dx` does not enter it); shells holding only FFT round-off are left out of the relative error.
The results are only printed with `--json`.

Outputs:
- `foo.bin.zfp` / `foo.bin.sz3` plus a sidecar `foo.bin.<ext>.meta.json` (shape, dtype, order,
  codec, codec version, mode, param, absolute error bound, ghost cells, source checksum and path). Decompression needs
  the sidecar.
- Default output dirs: `INPUT_DIR/<codec>-compressed/` and `INPUT_DIR/decompressed/`.
- Each batch run writes `LOG_DIR/run_<timestamp>.txt` (settings, versions, one line per file,
  summary; a log without a final `status:` line was interrupted). batch-compress also appends to
  `LOG_DIR/manifest.csv`, linked to the log by `run_id`; `--compute-error` adds each file's
  `max_abs_error` to it. A manifest with a different column layout (such as one from before
  `field_std` and `abs_bound` were added) is refused: move it or pass another `--manifest`.
- batch-decompress refuses to overwrite the original source file, and refuses to run if two inputs
  (e.g. `foo.bin.zfp` and `foo.bin.sz3`) would write the same output; pick one with `--pattern '*.zfp'`.

`scripts/batch_zfp.sh` and `scripts/batch_unzfp.sh` are example drivers that wrap batch-compress /
batch-decompress with zfp settings fixed at the top of each script (shape, mode, param, workers).
Edit and run the copies in `run/` (e.g. `run/batch_zfp.sh DATA_DIR OUT_DIR --dry-run`), so
`scripts/` stays unmodified.

## Polymer stress and conformation tensors (`tensor-compress`)

Viscoelastic DNS (FENE-P, Oldroyd-B, Giesekus, ...) write the polymer stress tau or the
conformation tensor C. C is symmetric positive definite, equals I at equilibrium and reaches
O(L2) in thin stretched sheets, so neither an absolute bound nor fixed-rate compression of the
raw components works: one wipes out the O(1) regions or wastes bits, and neither keeps C positive
definite. `tensor-compress` converts stress to C exactly, transforms C so that an absolute error
bound on each transformed field becomes a relative, structure-preserving error on C, and
compresses every transformed field as float64 with the codec's absolute mode (zfp
`fixed_accuracy`, SZ3 `abs`). `tensor-decompress` inverts it.

**Components are never inferred.** Give each component that is on disk with `--comp COMP=FILE[:K]`
(COMP is `xx yy zz xy xz yz`; K is the 0-based array index inside FILE, default 0). Files hold
`--arrays-per-file N` arrays of `--shape` back to back followed by `--trailer-bytes B`; every
input must be exactly that size. Extra arrays and the trailer are not stored.

**Stress is the default input.** `--input stress` reads tau = G (f(C) C - I) with `--modulus G`
(eta_p/lambda in solver units; give it to full precision) and inverts it in closed form:
A = I + tau/G, f = 1 + trA/L2 (`--peterlin L2`, f = L2/(L2 - trC), default) or
f = (L2 - 3 + trA)/L2 (`--peterlin L2-3`, f = (L2-3)/(L2 - trC)), C = A/f. FENE-P stress therefore
needs all three diagonal components. `--model oldroyd-b` has f = 1 (also right for Giesekus).
Pass `--input conformation` when the files hold C.

Routing (fixed by which components are present):

| components | transform | fields |
|---|---|---|
| all 6 | matrix log Psi = log C (eigendecomposition); FENE-P adds the trace field u = logit(trC/L2) and rescales the reconstruction to it | `psi_xx` .. `psi_yz` (+ `trace_u`) |
| 3 diagonals, FENE-P (`--diag-mode auto`) | trace + composition: u, log(Cxx/Czz), log(Cyy/Czz) | `trace_u`, `alr_xx`, `alr_yy` |
| other diagonals (or `--diag-mode independent`) | log Cii (FENE-P with 3 diagonals adds `trace_u`) | `log_xx`, ... |
| off-diagonal with both its diagonals | atanh(Cij / sqrt(Cii Cjj)) | `atanh_r_xy`, ... |
| off-diagonal without them | asinh(Cij) | `asinh_xy`, ... |

`--tol` is a relative target on C, mapped to an absolute bound per field: every eigenvalue
within (1+tol)^3 - 1 for the matrix log with trace rescaling (tol without it), every diagonal and
trC (and f) within tol, |dCij| <~ tol sqrt(Cii Cjj) for correlations, and about tol relative
(tol absolute near 0) for asinh. The reconstructed C stays positive definite (full tensor for the
matrix log, each 2x2 minor otherwise), 0 < trC < L2, and f is taken from the stored trace field,
so it stays accurate near the extensibility limit. Opt-outs for comparisons: `--no-matrix-log`,
`--diag-mode`, `--no-trace-correction`, and `--no-trace-field` (conformation input only).
Points that are not positive definite on input are floored or clipped and counted, never silently.

`--tol` bounds C, not tau. Since tau = G (f C - I) is a difference, its relative error is
unbounded where tau is near 0; its absolute error is about G tol f |C|. `--verify` decodes the
written files and checks every bound (transformed-space max error <= eps, eigenvalue, diagonal,
trace, f and correlation bounds, zero non-positive-definite reconstructions), and for stress also
reports the stress error per component (including max |dtau|/G). It writes
`OUT_PREFIX.verify.json` and exits 1 on FAIL.

```bash
tc=.venv/bin/turbcompress
# one file per component holding C (xx, yy, zz, yz only): trace+composition + correlation
$tc tensor-compress out/snap_0001000 --input conformation --model fene-p --L2 3600 \
    --comp xx=$DATA/C11_0001000.bin --comp yy=$DATA/C22_0001000.bin \
    --comp zz=$DATA/C33_0001000.bin --comp yz=$DATA/C23_0001000.bin \
    --shape 288 576 240 --dtype float64 --tol 1e-3 --codec sz3 --verify

# all six stress components packed in one file (+ one extra array and 24 trailer bytes)
f=$DATA/stress_0001000
$tc tensor-compress out/snap --model fene-p --L2 3600 --modulus 2.2321428571e-6 \
    --comp xx=$f:0 --comp xy=$f:1 --comp xz=$f:2 --comp yy=$f:3 --comp yz=$f:4 --comp zz=$f:5 \
    --arrays-per-file 7 --trailer-bytes 24 --shape 864 1728 576 --dtype float64 --tol 1e-3 --codec sz3

$tc tensor-decompress out/snap.tensor.json rec/                        # rec/snap.tau_xx.bin, ...
$tc tensor-decompress out/snap.tensor.json rec/ --output conformation  # rec/snap.C_xx.bin, ...
```

Outputs: `OUT_PREFIX.<field>.<ext>` with an ordinary sidecar (so `info` and `decompress` work on a
single transformed field), and `OUT_PREFIX.tensor.json`, written last, holding the model, inputs
(paths, array indices, sha256), routing, eps per field, floor/clip counts and transform constants.
`tensor-decompress` checks it against the field files and sidecars before decoding, and writes one
raw file per component in the input dtype and order. `--dry-run` prints the plan, eps and output
paths without reading data.

Work is done in slabs along the slowest axis; memory holds the float64 transformed fields plus
about 1.5 GB of workspace (roughly 7 fields x 8 bytes x points, e.g. ~55 GB for 864x1728x576
with all six components, more while a field is compressed). The matrix log costs about 1-2 s per
million points per pass (single-threaded). `scripts/tensor_compress.sh` and
`scripts/tensor_decompress.sh` loop over time steps; edit the copies in `run/` (re-run `setup.sh`
to get them).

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
mode = "abs"                    # default: the codec's default mode; "std" works with every codec
params = [1e-2, 1e-3, 1e-4]
```

Every file is compressed with every run's params, in memory and one point at a time (so timings
are clean). The whole config is checked first (unknown keys, codecs installed, valid modes, file
sizes match shape and dtype). An explicit `files` list is taken as given, without `field_regex`.
The output directory (`--out`, default `benchmarks/results/<config name>-<timestamp>/`) must be
empty or new, and gets:

- `results.csv`: one row per point, appended as it finishes: codec version, `field_std`,
  `abs_bound`, original and compressed bytes, ratio, bits per value, `max_abs_error`, `rms_error`, `mean_abs_error`,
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
commands into `demo/out/<codec>/`, does the same for channel-like u, v, w, p fields
(`demo/data/channel/`) with `--mode std`, and runs `structure_vs_chaos.toml` into `demo/out/benchmark/`.

## Adding a codec

1. Add `src/turbcompress/codecs/<name>.py` exposing `MODES`, `DEFAULT_MODE`,
   `ABSOLUTE_BOUND_MODES` (the first one also backs `std`),
   `compress(array, mode, param) -> bytes`, `decompress(data, shape, dtype) -> ndarray`,
   `version() -> str` and `error_grows_with_param(mode) -> bool` (see `zfp.py`, `sz3.py`).
   `decompress` should check the shape against the stream if the format records it.
2. Register its file extension in `_EXTENSIONS` in `codecs/__init__.py`.
3. Add an install extra in `pyproject.toml`, a `CodecCase` in `tests/conftest.py` (the shared
   tests then run against it), mode help in `cli.py`, and a row in the table above.
