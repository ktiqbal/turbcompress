from __future__ import annotations

import json
import math
import os
import re
import sys

import click

from .batch import (
    DEFAULT_COMPRESS_PATTERN,
    DEFAULT_COMPRESSED_REGEX,
    DEFAULT_DECOMPRESS_PATTERNS,
    DEFAULT_FIELD_REGEX,
)
from .codecs import CodecUnavailable, check_mode, codec_names, extension, get_codec, has_absolute_bound
from .metadata import FieldMetadata, metadata_path_for
from .pipeline import compress_file, decompress_file

_SHAPE_INT = re.compile(r"^[0-9]+$")


class ShapeCommand(click.Command):
    """Command whose --shape takes 1-4 space-separated ints, e.g. --shape 512 256 360.

    click options have a fixed nargs, so before parsing, the run of pure-integer
    tokens after --shape is folded into one comma-separated value ("512,256,360"),
    which _parse_shape then splits. A non-integer token (an option or a path)
    ends the run, so positional arguments after --shape are not swallowed.
    --shape 512,256,360 and --shape=512,256,360 work too.
    """

    def parse_args(self, ctx, args):
        folded = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--":
                folded.extend(args[i:])
                break
            if a == "--shape":
                j = i + 1
                while j < len(args) and _SHAPE_INT.match(args[j]):
                    j += 1
                if j > i + 1:
                    folded += ["--shape", ",".join(args[i + 1:j])]
                    i = j
                    continue
            folded.append(a)
            i += 1
        return super().parse_args(ctx, folded)


def _parse_shape(ctx, param, value):
    if value is None:
        return None
    parts = [p for p in re.split(r"[,\sx]+", value.strip()) if p]
    try:
        shape = tuple(int(p) for p in parts)
    except ValueError:
        raise click.BadParameter(f"expected 1-4 integers, got {value!r}")
    if not 1 <= len(shape) <= 4:
        raise click.BadParameter(f"takes 1-4 dims, got {len(shape)}")
    if any(n < 1 for n in shape):
        raise click.BadParameter(f"dims must be positive, got {shape}")
    return shape


def _parse_ghost(ctx, param, value):
    if not value:
        return (0, 0, 0)
    return tuple(int(v) for v in value)


def _parse_limit(ctx, param, value):
    if value is None or value == "all":
        return None
    if not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise click.BadParameter(f"must be a positive integer or 'all', got {value!r}")
    return int(value)


def _parse_field_regex(ctx, param, value):
    if value in (None, "", "none"):
        return None
    try:
        re.compile(value)
    except re.error as e:
        raise click.BadParameter(f"invalid regex {value!r}: {e}")
    return value


# ---------------------------------------------------------------------------
# shared options
# ---------------------------------------------------------------------------

_shape_opt = click.option(
    "--shape",
    required=True,
    callback=_parse_shape,
    metavar="NX [NY [NZ [NW]]]",
    help="Array shape, 1-4 integers (e.g. --shape 512 256 360).",
)
_dtype_opt = click.option(
    "--dtype", default="float32", show_default=True, help="NumPy dtype string."
)
_order_opt = click.option(
    "--order",
    default="F",
    show_default=True,
    type=click.Choice(["C", "F"]),
    help="Memory order.",
)
_codec_opt = click.option(
    "--codec",
    required=True,
    type=click.Choice(codec_names()),
    help="Compressor to use.",
)
_mode_opt = click.option(
    "--mode",
    default=None,
    help="Codec mode (default: the codec's default). "
         "zfp: fixed_accuracy (default), fixed_rate, fixed_precision. "
         "sz3: abs (default), rel, psnr, l2norm. "
         "Any codec: std (absolute bound scaled by the field's standard deviation).",
)
_param_opt = click.option(
    "--param",
    type=float,
    required=True,
    help="Mode parameter. zfp: fixed_accuracy = absolute error tolerance, "
         "fixed_rate = bits per value, fixed_precision = bit planes kept. "
         "sz3: abs = absolute error bound, rel = error bound as a fraction of the "
         "value range, psnr = minimum PSNR in dB, l2norm = bound on the L2 norm of the error. "
         "std = kappa_eps, giving the absolute error bound kappa_eps * std(field), e.g. 1e-3.",
)
_json_opt = click.option(
    "--json", "as_json", is_flag=True, default=False, help="Output as JSON."
)
_limit_opt = click.option(
    "--limit",
    default="3",
    show_default=True,
    callback=_parse_limit,
    metavar="N|all",
    help="Process only the first N selected files (in name order); 'all' for every file.",
)
_dry_run_opt = click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="List the files that would be processed / skipped and exit; writes nothing.",
)
_workers_opt = click.option("--workers", default=1, show_default=True, type=click.IntRange(min=1))
_log_dir_opt = click.option(
    "--log-dir", default=None,
    help="Directory for run_<timestamp>.txt (and batch-compress's default manifest) [default: OUTPUT_DIR].",
)


def _resolve_mode(codec, mode):
    """Return mode (or the codec's default), checked against the codec."""
    try:
        c = get_codec(codec)
        mode = mode or c.DEFAULT_MODE
        check_mode(codec, mode)
    except CodecUnavailable as e:
        raise click.ClickException(str(e))
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--mode")
    return mode


def _field_regex_opt(default):
    return click.option(
        "--field-regex",
        default=default,
        show_default=True,
        callback=_parse_field_regex,
        help="Only file names matching this regex are processed (after --pattern); "
             "'' or 'none' disables the check.",
    )


# ---------------------------------------------------------------------------
# CLI root
# ---------------------------------------------------------------------------


@click.group()
def cli() -> None:
    """turbcompress -- lossy compression and benchmarking of turbulent flow fields."""


# ---------------------------------------------------------------------------
# compress
# ---------------------------------------------------------------------------


@cli.command(cls=ShapeCommand)
@click.argument("input_file")
@click.argument("output_file")
@_codec_opt
@_shape_opt
@_dtype_opt
@_order_opt
@_mode_opt
@_param_opt
@click.option(
    "--ghost",
    nargs=3,
    type=int,
    default=(0, 0, 0),
    show_default=True,
    metavar="GX GY GZ",
    help="Ghost cell widths to strip before compression.",
)
@_json_opt
def compress(input_file, output_file, codec, shape, dtype, order, mode, param, ghost, as_json):
    """Compress a raw binary field to OUTPUT_FILE + sidecar OUTPUT_FILE.meta.json."""
    mode = _resolve_mode(codec, mode)
    meta = compress_file(
        input_file, output_file,
        shape=tuple(shape), dtype=dtype, codec=codec, mode=mode, param=param,
        order=order, ghost=tuple(ghost),
    )
    if as_json:
        with open(metadata_path_for(output_file)) as f:
            click.echo(f.read())
    else:
        click.echo(f"Compressed  -> {output_file}")
        click.echo(f"Metadata    -> {metadata_path_for(output_file)}")
        click.echo(f"Shape       : {meta.shape}")
        click.echo(f"Codec       : {meta.codec} {meta.codec_version}")
        click.echo(f"Mode/param  : {meta.mode} / {meta.param}")
        if meta.field_std is not None:
            click.echo(f"Std bound   : field std {meta.field_std:.6g} -> max abs error {meta.abs_bound:.6g}")


# ---------------------------------------------------------------------------
# decompress
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("input_file")
@click.argument("output_file")
@click.option("--meta", "meta_path", default=None, help="Path to .meta.json (default: auto-detect).")
@click.option("--restore-ghost", is_flag=True, default=False, help="Re-pad ghost cells after decompression.")
def decompress(input_file, output_file, meta_path, restore_ghost):
    """Decompress a compressed file back to raw binary (codec from the sidecar)."""
    meta = FieldMetadata.from_json(meta_path) if meta_path else None
    decompress_file(input_file, output_file, meta=meta, restore_ghost=restore_ghost)
    click.echo(f"Decompressed -> {output_file}")


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


@cli.command(cls=ShapeCommand)
@click.argument("raw_file")
@_codec_opt
@_shape_opt
@_dtype_opt
@_order_opt
@_mode_opt
@_param_opt
@click.option("--threshold", type=float, default=None,
              help="max_abs_error pass/fail threshold [default: the absolute error bound of the mode; "
                   "required for modes without one].")
@click.option("--check-spectrum", is_flag=True, default=False)
@click.option("--dx", nargs=3, type=float, default=None, metavar="DX DY DZ", help="Grid spacing (required with --check-spectrum).")
@_json_opt
def verify(raw_file, codec, shape, dtype, order, mode, param, threshold, check_spectrum, dx, as_json):
    """Round-trip compress/decompress and report error metrics."""
    from .verify import verify_roundtrip

    mode = _resolve_mode(codec, mode)
    if threshold is None and not has_absolute_bound(codec, mode):
        raise click.UsageError(f"--threshold is required: {codec} {mode} has no absolute error bound")
    result = verify_roundtrip(
        raw_file,
        shape=tuple(shape),
        dtype=dtype,
        codec=codec,
        mode=mode,
        param=param,
        max_abs_error_threshold=threshold,
        check_spectrum=check_spectrum,
        dx=tuple(dx) if dx else None,
        order=order,
    )

    if as_json:
        click.echo(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["passed"] else "FAIL"
        click.echo(f"[{status}] max_abs_error = {result['max_abs_error']:.3e}  (threshold {result['max_abs_error_threshold']:.3e})")
        if result["field_std"] is not None:
            click.echo(f"  field std        : {result['field_std']:.3e}")
        click.echo(f"  rms_error        : {result['rms_error']:.3e}")
        click.echo(f"  compression_ratio: {result['compression_ratio']:.2f}x")

    if not result["passed"]:
        sys.exit(1)


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------


@cli.command(cls=ShapeCommand)
@click.argument("raw_file")
@_codec_opt
@_shape_opt
@_dtype_opt
@_order_opt
@_mode_opt
@click.option("--values", multiple=True, type=float, required=True, metavar="VAL", help="Param values to sweep (repeat flag).")
@click.option("--out", "out_path", required=True, help="Output CSV path.")
@_json_opt
def sweep(raw_file, codec, shape, dtype, order, mode, values, out_path, as_json):
    """Sweep compression params and export error/ratio curve to CSV."""
    from .io import read_raw_binary
    from .sweep import sweep_params, sweep_to_csv

    mode = _resolve_mode(codec, mode)
    array = read_raw_binary(raw_file, tuple(shape), dtype, order)
    results = sweep_params(array, codec, mode, list(values))
    sweep_to_csv(results, out_path)

    if as_json:
        click.echo(json.dumps(results, indent=2))
    else:
        click.echo(f"Sweep written to {out_path} ({len(results)} points)")
        click.echo(f"  {'param':>12}  {'ratio':>8}  {'max_abs_err':>14}")
        for r in results:
            click.echo(f"  {r['param']:>12g}  {r['compression_ratio']:>8.2f}  {r['max_abs_error']:>14.3e}")


# ---------------------------------------------------------------------------
# batch helpers
# ---------------------------------------------------------------------------


def _select(input_dir, pattern, field_regex, limit):
    from .batch import select_files

    try:
        return select_files(input_dir, pattern, field_regex, limit)
    except (FileNotFoundError, ValueError) as e:
        raise click.ClickException(str(e))


def _echo_selection_lists(sel, limit, notes):
    """Dry-run listing. notes maps a path to a remark shown after its name."""
    click.echo(f"\nwould process ({len(sel.files)}):")
    for p in sel.files:
        note = notes.get(p)
        click.echo(f"  {os.path.basename(p)}" + (f"  ({note})" if note else ""))
    click.echo(f"\nskipped, not a regular file matching --field-regex ({len(sel.skipped)}):")
    for name in sel.skipped:
        click.echo(f"  {name}")
    click.echo(f"\nleft out by --limit ({len(sel.limited)}):")
    for p in sel.limited:
        click.echo(f"  {os.path.basename(p)}")


def _echo_out_dir(out_dir):
    click.echo(f"output dir  : {out_dir}" + ("" if os.path.isdir(out_dir) else " (does not exist, would be created)"))


def _echo_progress(r, from_key, to_key):
    name = os.path.basename(r["source_file"])
    if r["status"] == "ok":
        ratio = r["compressed_bytes"] and r["original_bytes"] / r["compressed_bytes"]
        deleted = "  source deleted" if r.get("source_deleted") else ""
        click.echo(f"  ok      {name}  {r[from_key]:,} -> {r[to_key]:,} bytes  ({ratio:.2f}x){deleted}")
    else:
        click.echo(f"  FAILED  {name}: {r['error']}", err=True)


def _compress_progress(r):
    _echo_progress(r, "original_bytes", "compressed_bytes")


def _decompress_progress(r):
    _echo_progress(r, "compressed_bytes", "original_bytes")


def _echo_summary(res, delete=False):
    n = len(res.results)
    click.echo("\n=== batch summary ===")
    click.echo(f"files ok         : {n - len(res.failed)} / {n}")
    if res.total_compressed > 0:
        click.echo(f"original total   : {res.total_original:,} bytes")
        click.echo(f"compressed total : {res.total_compressed:,} bytes")
        click.echo(f"overall ratio    : {res.total_original / res.total_compressed:.2f}x")
    if delete:
        click.echo(f"sources deleted  : {res.n_deleted}")
    click.echo(f"run log          : {res.log_path}")
    if res.manifest_path:
        click.echo(f"manifest         : {res.manifest_path}")
    if res.failed:
        click.echo(f"failed           : {' '.join(res.failed)}", err=True)


# ---------------------------------------------------------------------------
# batch-compress
# ---------------------------------------------------------------------------


@cli.command("batch-compress", cls=ShapeCommand)
@click.argument("input_dir")
@click.argument("output_dir", required=False)
@_codec_opt
@_shape_opt
@_dtype_opt
@_order_opt
@_mode_opt
@_param_opt
@click.option("--pattern", default=DEFAULT_COMPRESS_PATTERN, show_default=True, help="File name glob inside INPUT_DIR.")
@_field_regex_opt(DEFAULT_FIELD_REGEX)
@_limit_opt
@_dry_run_opt
@_workers_opt
@click.option("--manifest", "manifest_path", default=None, help="Manifest CSV to append to (default: LOG_DIR/manifest.csv).")
@click.option("--compute-error", is_flag=True, default=False, help="Compute max_abs_error per file (slower).")
@click.option("--ghost", nargs=3, type=int, default=(0, 0, 0), show_default=True, metavar="GX GY GZ", help="Ghost cell widths to strip before compression.")
@_log_dir_opt
@click.option("--delete", is_flag=True, default=False,
              help="Delete each source file once its compressed file, read back from disk, meets the error "
                   "bound. Needs a mode with an absolute bound (std, zfp fixed_accuracy, sz3 abs) and no --ghost; "
                   "implies --compute-error.")
def batch_compress(input_dir, output_dir, codec, shape, dtype, order, mode, param, pattern, field_regex,
                   limit, dry_run, workers, manifest_path, compute_error, ghost, log_dir, delete):
    """Compress the field files in INPUT_DIR matching --pattern and --field-regex.

    OUTPUT_DIR defaults to INPUT_DIR/<codec>-compressed and may be INPUT_DIR
    itself. Only the first --limit files (default 3) are compressed; pass --limit
    all for every file. Each run writes LOG_DIR/run_<timestamp>.txt and appends to
    the manifest. A failing file is recorded and the run continues; the exit code
    is 1 if any failed. With --delete a file whose check fails keeps its source.
    """
    from .batch import batch_compress as _batch_compress
    from .batch import check_delete_allowed, default_compress_dir
    from .io import expected_nbytes

    mode = _resolve_mode(codec, mode)
    if delete:
        try:
            check_delete_allowed(codec, mode, ghost)
        except ValueError as e:
            raise click.UsageError(str(e))
    sel = _select(input_dir, pattern, field_regex, limit)
    out_dir = output_dir or default_compress_dir(input_dir, codec)
    log_dir = log_dir or out_dir

    def header():
        click.echo(f"input dir   : {input_dir}")
        click.echo(f"pattern     : {pattern}   field regex: {field_regex or 'none'}")
        click.echo(f"limit       : {sel.limit_str(limit)}")
        click.echo(f"shape       : {' '.join(map(str, shape))}   dtype: {dtype}   order: {order}")
        click.echo(f"codec       : {codec} {mode} / {param}")
        if delete:
            click.echo("delete      : each source is removed once its compressed file passes the check")

    if dry_run:
        click.echo("dry run: nothing will be compressed, written or deleted")
        header()
        _echo_out_dir(out_dir)
        click.echo(f"log dir     : {log_dir}")
        expected = expected_nbytes(shape, dtype)
        notes = {}
        for p in sel.files:
            remarks = []
            size = os.path.getsize(p)
            if size != expected:
                remarks.append(f"size {size:,} bytes != {expected:,} for this shape/dtype -- would fail")
            if os.path.exists(os.path.join(out_dir, os.path.basename(p) + extension(codec))):
                remarks.append(f"existing {extension(codec)} would be overwritten")
            notes[p] = "; ".join(remarks)
        _echo_selection_lists(sel, limit, notes)
        if delete:
            click.echo(f"{len(sel.files)} source file(s) would be deleted after verification")
        return

    if sel.skipped:
        click.echo(f"warning: skipping {len(sel.skipped)} matched name(s) that are not regular files matching --field-regex: {' '.join(sel.skipped)}", err=True)
    header()
    click.echo(f"output dir  : {out_dir}")
    click.echo(f"log dir     : {log_dir}\n")
    try:
        res = _batch_compress(
            input_dir, out_dir,
            shape=tuple(shape), dtype=dtype, codec=codec, mode=mode, param=param,
            pattern=pattern, n_workers=workers, manifest_path=manifest_path,
            compute_error=compute_error, order=order, ghost=tuple(ghost),
            field_regex=field_regex, limit=limit, selection=sel, progress=_compress_progress,
            log_dir=log_dir, delete=delete,
        )
    except ValueError as e:  # e.g. incompatible existing manifest
        raise click.ClickException(str(e))
    _echo_summary(res, delete)
    if res.failed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# batch-decompress
# ---------------------------------------------------------------------------


@cli.command("batch-decompress")
@click.argument("input_dir")
@click.argument("output_dir", required=False)
@click.option("--pattern", default=None,
              help=f"File name glob inside INPUT_DIR [default: {' '.join(DEFAULT_DECOMPRESS_PATTERNS)}].")
@_field_regex_opt(DEFAULT_COMPRESSED_REGEX)
@_limit_opt
@_dry_run_opt
@_workers_opt
@_log_dir_opt
def batch_decompress(input_dir, output_dir, pattern, field_regex, limit, dry_run, workers, log_dir):
    """Decompress the compressed files in INPUT_DIR matching --pattern and --field-regex.

    Each file's codec is read from its sidecar, so a directory may mix codecs.
    OUTPUT_DIR defaults to INPUT_DIR/decompressed. Only the first --limit files
    (default 3) are decompressed; pass --limit all for every file. A file whose
    output would overwrite its original raw source is refused. Each run writes
    LOG_DIR/run_<timestamp>.txt; the exit code is 1 if any file failed.
    """
    from .batch import batch_decompress as _batch_decompress
    from .batch import decompressed_path, default_decompress_dir, output_clashes, patterns_str

    pattern = pattern or DEFAULT_DECOMPRESS_PATTERNS
    sel = _select(input_dir, pattern, field_regex, limit)
    out_dir = output_dir or default_decompress_dir(input_dir)

    def header():
        click.echo(f"input dir   : {input_dir}")
        click.echo(f"pattern     : {patterns_str(pattern)}   field regex: {field_regex or 'none'}")
        click.echo(f"limit       : {sel.limit_str(limit)}")

    if dry_run:
        click.echo("dry run: nothing will be decompressed or written")
        header()
        _echo_out_dir(out_dir)
        click.echo(f"log dir     : {log_dir or out_dir}")
        notes = {}
        clashes = output_clashes(sel.files, out_dir)
        for p in sel.files:
            remarks = []
            out_path = decompressed_path(p, out_dir)
            meta_path = metadata_path_for(p)
            if out_path in clashes:
                others = [os.path.basename(q) for q in clashes[out_path] if q != p]
                remarks.append(f"same output as {', '.join(others)} -- run would be refused")
            if not os.path.exists(meta_path):
                remarks.append("no .meta.json sidecar -- would fail")
            else:
                try:
                    src = FieldMetadata.from_json(meta_path).source_path
                except ValueError as e:
                    remarks.append(f"unreadable sidecar ({e}) -- would fail")
                    src = None
                if src and os.path.abspath(out_path) == os.path.abspath(src):
                    remarks.append("output is the original source file -- would be refused")
            if os.path.exists(out_path):
                remarks.append("existing output would be overwritten")
            notes[p] = "; ".join(remarks)
        _echo_selection_lists(sel, limit, notes)
        return

    if sel.skipped:
        click.echo(f"warning: skipping {len(sel.skipped)} matched name(s) that are not regular files matching --field-regex: {' '.join(sel.skipped)}", err=True)
    header()
    click.echo(f"output dir  : {out_dir}")
    click.echo(f"log dir     : {log_dir or out_dir}\n")
    try:
        res = _batch_decompress(
            input_dir, out_dir, pattern=pattern, n_workers=workers,
            field_regex=field_regex, limit=limit, selection=sel, progress=_decompress_progress,
            log_dir=log_dir,
        )
    except ValueError as e:  # e.g. foo.bin.zfp and foo.bin.sz3 both selected
        raise click.ClickException(str(e))
    _echo_summary(res)
    if res.failed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", "out_dir", default=None,
              help="Output directory [default: benchmarks/results/<config name>-<timestamp>].")
@_dry_run_opt
def benchmark(config, out_dir, dry_run):
    """Compress every dataset file in CONFIG (TOML) with every run's params and
    record ratio, error and speed in OUT/results.csv, plus ratio_vs_error.png.

    The whole config is checked (codecs installed, modes valid, file sizes match
    shape and dtype) before anything runs. Exit code 1 if any point failed.
    """
    from datetime import datetime

    from .benchmark import ConfigError, load_config, run_benchmark

    try:
        cfg = load_config(config)
    except ConfigError as e:
        raise click.ClickException(str(e))

    for ds in cfg.datasets:
        click.echo(f"dataset {ds.name}: {ds.dir}  shape {ds.shape} {ds.dtype} order {ds.order}")
        for f in ds.files:
            click.echo(f"  {os.path.basename(f)}")
    for r in cfg.runs:
        click.echo(f"run {r.codec} {r.mode}: {', '.join(f'{p:g}' for p in r.params)}")
    click.echo(f"{cfg.n_points} points")
    if dry_run:
        click.echo("dry run: nothing was compressed or written")
        return

    if out_dir is None:
        stem = os.path.splitext(os.path.basename(config))[0]
        out_dir = os.path.join("benchmarks", "results", f"{stem}-{datetime.now():%Y%m%d-%H%M%S}")
    click.echo(f"output dir: {os.path.abspath(out_dir)}\n")

    def progress(row):
        where = f"{row['dataset']}/{row['file']}  {row['codec']} {row['mode']} {row['param']:g}"
        if row["status"] == "ok":
            click.echo(f"  ok      {where}  ratio {row['compression_ratio']:.2f}x  "
                       f"max err/range {row['max_abs_error_over_range']:.2e}")
        else:
            click.echo(f"  FAILED  {where}: {row['error']}")

    try:
        res = run_benchmark(cfg, out_dir, progress=progress)
    except FileExistsError as e:
        raise click.ClickException(str(e))
    click.echo(f"\n{len(res.rows)} points, {res.failed} failed")
    click.echo(f"results : {res.csv_path}")
    click.echo(f"plot    : {res.plot_path}")
    click.echo(f"run log : {res.log_path}")
    if res.failed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# tensor-compress / tensor-decompress
# ---------------------------------------------------------------------------

_COMP_SPEC = re.compile(r"^(xx|yy|zz|xy|xz|yz)=(.+?)(?::([0-9]+))?$")


def _parse_comps(ctx, param, values):
    from .tensor_pipeline import ComponentSource

    sources = {}
    for v in values:
        m = _COMP_SPEC.match(v)
        if not m:
            raise click.BadParameter(f"expected COMP=FILE[:K] with COMP one of xx,yy,zz,xy,xz,yz; got {v!r}")
        comp, path, index = m.group(1), m.group(2), m.group(3)
        if comp in sources:
            raise click.BadParameter(f"component {comp} given more than once")
        sources[comp] = ComponentSource(path, int(index) if index is not None else 0)
    return sources


@cli.command("tensor-compress", cls=ShapeCommand)
@click.argument("out_prefix")
@click.option("--comp", "sources", multiple=True, required=True, callback=_parse_comps, metavar="COMP=FILE[:K]",
              help="A tensor component on disk (repeat per component): COMP is xx, yy, zz, xy, xz or yz, "
                   "K the 0-based array index in FILE (default 0).")
@_shape_opt
@click.option("--dtype", default="float32", show_default=True, type=click.Choice(["float32", "float64"]))
@_order_opt
@click.option("--arrays-per-file", default=1, show_default=True, type=click.IntRange(min=1),
              help="Arrays of --shape stored back to back in every input file.")
@click.option("--trailer-bytes", default=0, show_default=True, type=click.IntRange(min=0),
              help="Bytes after the last array in every input file.")
@click.option("--input", "quantity", default="stress", show_default=True,
              type=click.Choice(["stress", "conformation"]),
              help="What the files hold: polymer stress tau = G (f(C) C - I), or the conformation tensor C.")
@click.option("--model", required=True, type=click.Choice(["fene-p", "oldroyd-b"]),
              help="fene-p: f = L2/(L2 - trC) (or (L2-3)/(L2 - trC)); oldroyd-b: f = 1 (also Giesekus).")
@click.option("--L2", "L2", type=float, default=None, help="FENE-P maximum extensibility squared.")
@click.option("--peterlin", type=click.Choice(["L2", "L2-3"]), default=None,
              help="FENE-P Peterlin numerator: L2 -> f = L2/(L2 - trC), L2-3 -> f = (L2-3)/(L2 - trC) [default: L2].")
@click.option("--modulus", type=float, default=None,
              help="G in tau = G (f C - I), e.g. eta_p/lambda in solver units (stress input only).")
@click.option("--tol", type=float, required=True,
              help="Target relative tolerance on C (eigenvalues for the matrix log, diagonals, trace); "
                   "mapped to an absolute bound per transformed field.")
@_codec_opt
@click.option("--diag-mode", default="auto", show_default=True, type=click.Choice(["auto", "independent", "trace-comp"]),
              help="Diagonals without the matrix log: trace+composition (auto for FENE-P) or log of each.")
@click.option("--no-matrix-log", is_flag=True, default=False, help="With all 6 components, do not use the matrix log.")
@click.option("--no-trace-field", is_flag=True, default=False, help="Do not store the FENE-P trace field.")
@click.option("--no-trace-correction", is_flag=True, default=False,
              help="Do not rescale the matrix-log reconstruction to the stored trace.")
@click.option("--verify", is_flag=True, default=False,
              help="Decode the written files and check every error bound; writes OUT_PREFIX.verify.json, exit 1 on FAIL.")
@_dry_run_opt
@_json_opt
def tensor_compress(out_prefix, sources, shape, dtype, order, arrays_per_file, trailer_bytes, quantity, model, L2,
                    peterlin, modulus, tol, codec, diag_mode, no_matrix_log, no_trace_field, no_trace_correction,
                    verify, dry_run, as_json):
    """Transform and compress one snapshot of a stress / conformation tensor.

    Writes OUT_PREFIX.<field>.<ext> (+ .meta.json) per transformed field and OUT_PREFIX.tensor.json.
    Components are never inferred: give each one present on disk with --comp.
    """
    import dataclasses

    from .conformation import Model
    from .io import RawLayout
    from .tensor_pipeline import TensorJob, check_inputs, check_settings, compress_tensor, field_path, report_path

    if model == "fene-p":
        if L2 is None:
            raise click.UsageError("--model fene-p needs --L2")
        peterlin = peterlin or "L2"
    elif L2 is not None or peterlin is not None:
        raise click.UsageError("--L2 and --peterlin only apply to --model fene-p")
    try:
        job = TensorJob(
            sources=sources, layout=RawLayout(tuple(shape), dtype, order, arrays_per_file, trailer_bytes),
            quantity=quantity, model=Model(model, L2, peterlin), modulus=modulus, tol=tol, codec=codec,
            diag_mode=diag_mode, use_matrix_log=not no_matrix_log,
            trace_field=False if no_trace_field else None,
            trace_correction=False if no_trace_correction else None,
        )
        p, eps = check_settings(job)
    except CodecUnavailable as e:
        raise click.ClickException(str(e))
    except ValueError as e:
        raise click.UsageError(str(e))
    try:
        check_inputs(job)
    except (OSError, ValueError) as e:
        raise click.ClickException(str(e))

    if not as_json:
        click.echo(f"input      : {quantity}, {p.model.kind}"
                   + (f" L2={L2:g} peterlin={peterlin}" if p.model.finite else "")
                   + (f" G={modulus:g}" if modulus is not None else ""))
        click.echo(f"layout     : shape {tuple(shape)} {dtype} order {order}, "
                   f"{arrays_per_file} array(s)/file + {trailer_bytes} trailer bytes")
        for c in p.components:
            click.echo(f"  {c} = {sources[c].path}[{sources[c].index}]")
        click.echo(f"plan       : {p.describe()}")
        click.echo(f"tol        : {tol:g}  codec {codec} {job.mode}")
    if dry_run:
        for f in p.fields:
            click.echo(f"  {f.name:12s} {f.transform:13s} eps {eps[f.name]:.4g}  -> {field_path(out_prefix, f.name, codec)}")
        click.echo(f"group file : {out_prefix}.tensor.json")
        click.echo("dry run: nothing was read or written")
        return

    def progress(msg):
        click.echo(f"... {msg}", err=True)

    try:
        group, report = compress_tensor(out_prefix, job, verify=verify, progress=progress)
    except (OSError, ValueError) as e:
        raise click.ClickException(str(e))

    n_points = math.prod(shape)
    for k, v in group.counts.items():
        if v:
            click.echo(f"warning: {k}: {v}", err=True)
    if as_json:
        click.echo(json.dumps({"group": dataclasses.asdict(group), "verify": report}, indent=2))
    else:
        total = 0
        for f in group.fields:
            total += f.compressed_bytes
            click.echo(f"  {f.name:12s} {f.transform:13s} eps {f.eps:.4g}  {f.compressed_bytes:>12,d} B  "
                       f"{8 * f.compressed_bytes / n_points:6.3f} bits/value")
        click.echo(f"counts     : " + ", ".join(f"{k}={v}" for k, v in group.counts.items()))
        click.echo(f"total      : {group.original_bytes:,d} -> {total:,d} B  ratio {group.original_bytes / total:.2f}x")
        click.echo(f"group file : {out_prefix}.tensor.json")
        if report is not None:
            click.echo(f"verify     : {'PASS' if report['passed'] else 'FAIL'} -> {report_path(out_prefix)}")
            for name, t in report["transformed"].items():
                if not t["passed"]:
                    click.echo(f"  FAIL {name}: max error {t['max_abs_error']:.4g} > eps {t['eps']:.4g}")
            for k, ch in report["bounds"].items():
                if not ch["passed"]:
                    click.echo(f"  FAIL {k}: {ch['value']:.4g} > bound {ch['bound']:.4g}")
            for k, n in report["structure_violations"].items():
                if n:
                    click.echo(f"  FAIL {k}: {n}")
    if report is not None and not report["passed"]:
        sys.exit(1)


@cli.command("tensor-decompress")
@click.argument("group_file")
@click.argument("out_dir")
@click.option("--output", type=click.Choice(["stress", "conformation"]), default=None,
              help="Quantity to write [default: the one that was compressed].")
def tensor_decompress(group_file, out_dir, output):
    """Decode a tensor group (GROUP_FILE = OUT_PREFIX.tensor.json) and write one raw file per
    component to OUT_DIR as <stem>.tau_<comp>.bin or <stem>.C_<comp>.bin, in the input dtype and order."""
    from .metadata import TensorMetadata
    from .tensor_pipeline import decompress_tensor

    try:
        g = TensorMetadata.from_json(group_file)
    except (OSError, ValueError) as e:
        raise click.ClickException(str(e))
    if output == "stress" and g.input != "stress":
        raise click.BadParameter("this group holds conformation input, so it has no modulus for stress output",
                                 param_hint="--output")
    try:
        paths = decompress_tensor(group_file, out_dir, output=output,
                                  progress=lambda msg: click.echo(f"... {msg}", err=True))
    except (OSError, ValueError) as e:
        raise click.ClickException(str(e))
    for c, path in paths.items():
        click.echo(f"{c} -> {path}")


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("compressed_file")
@_json_opt
def info(compressed_file, as_json):
    """Pretty-print the sidecar metadata for a compressed file."""
    import dataclasses

    meta = FieldMetadata.from_json(metadata_path_for(compressed_file))
    if as_json:
        click.echo(json.dumps(dataclasses.asdict(meta), indent=2))
    else:
        click.echo(f"File       : {compressed_file}")
        click.echo(f"Shape      : {meta.shape}")
        click.echo(f"Dtype      : {meta.dtype}  order={meta.order}")
        click.echo(f"Codec      : {meta.codec} {meta.codec_version or ''}")
        click.echo(f"Mode       : {meta.mode}  param={meta.param}")
        if meta.field_std is not None:
            click.echo(f"Field std  : {meta.field_std}")
        if meta.abs_bound is not None:
            click.echo(f"Abs bound  : {meta.abs_bound}")
        click.echo(f"Ghost cells: {meta.ghost_cells}")
        click.echo(f"Checksum   : {meta.source_checksum or 'n/a'}")
        click.echo(f"Source     : {meta.source_path or 'n/a'}")
        if meta.notes:
            click.echo(f"Notes      : {meta.notes}")
