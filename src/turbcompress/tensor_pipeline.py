"""Compress / decompress one snapshot of a polymer stress or conformation tensor.

Components are read from raw files (one array per file, or several arrays packed in one file),
stress is converted exactly to conformation, the conformation is transformed field by field
(see conformation.py) and every transformed field is compressed as float64 with the codec's
absolute-error mode. All pointwise work runs on slabs along the slowest axis, so memory holds
the transformed fields plus one slab of workspace.
"""
from __future__ import annotations

import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from . import conformation as cf
from .codecs import extension, get_codec
from .io import RawLayout, atomic_write_bytes, atomic_writer, check_layout_size, checksum_file, open_array
from .metadata import (
    FieldMetadata,
    TENSOR_FORMAT_VERSION,
    TensorField,
    TensorMetadata,
    metadata_path_for,
    tensor_metadata_path,
)
from .metrics import RunningErrorStats
from .pipeline import compress_array, decompress_bytes

SLAB_POINTS = 2**22
QUANTITIES = ("stress", "conformation")


@dataclass(frozen=True)
class ComponentSource:
    path: str
    index: int = 0


@dataclass(frozen=True)
class TensorJob:
    """Everything that defines how one snapshot is read, converted, transformed and compressed.

    diag_mode, use_matrix_log, trace_field and trace_correction are the requested settings
    (None = the routing default); plan() resolves them.
    """

    sources: dict  # component -> ComponentSource
    layout: RawLayout
    quantity: str
    model: cf.Model
    modulus: Optional[float]
    tol: float
    codec: str
    diag_mode: str = "auto"
    use_matrix_log: bool = True
    trace_field: Optional[bool] = None
    trace_correction: Optional[bool] = None

    @property
    def mode(self) -> str:
        return get_codec(self.codec).ABSOLUTE_BOUND_MODES[0]


def check_settings(job: TensorJob) -> tuple[cf.Plan, dict]:
    """Validate a job without touching any file; returns (plan, eps per field). Raises ValueError."""
    if job.quantity not in QUANTITIES:
        raise ValueError(f"unknown input quantity {job.quantity!r}; choose from {', '.join(QUANTITIES)}")
    if not job.tol > 0:
        raise ValueError(f"tol must be > 0, got {job.tol}")
    comps = cf.canonical(job.sources)
    if job.quantity == "stress":
        if job.modulus is None or not job.modulus > 0:
            raise ValueError("stress input needs a modulus G > 0 (tau = G (f C - I))")
        if job.model.finite and not set(cf.DIAG) <= set(comps):
            raise ValueError(
                "FENE-P stress can only be converted to conformation with all three diagonal "
                "components (the trace sets the Peterlin factor)"
            )
        if job.model.finite and job.trace_field is False:
            raise ValueError(
                "the trace field cannot be disabled for FENE-P stress input: converting back to "
                "stress needs a Peterlin factor with 0 < trC < L2 guaranteed"
            )
    elif job.modulus is not None:
        raise ValueError("a modulus is only used with stress input")
    seen: dict = {}
    for c, src in job.sources.items():
        if not 0 <= src.index < job.layout.arrays_per_file:
            raise ValueError(
                f"{c}: array index {src.index} out of range for {job.layout.arrays_per_file} array(s) per file"
            )
        key = (os.path.abspath(src.path), src.index)
        if key in seen:
            raise ValueError(f"{c} and {seen[key]} both point to array {src.index} of {src.path}")
        seen[key] = c
    p = cf.plan(comps, job.model, job.diag_mode, job.use_matrix_log, job.trace_field, job.trace_correction)
    return p, cf.field_eps(p, job.tol)


def check_inputs(job: TensorJob) -> None:
    """Every input file exists and has exactly the size the layout implies. Raises OSError/ValueError."""
    for path in sorted({src.path for src in job.sources.values()}):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"input file not found: {path}")
        check_layout_size(path, job.layout)


def field_path(out_prefix: str, name: str, codec: str) -> str:
    return f"{out_prefix}.{name}{extension(codec)}"


def report_path(out_prefix: str) -> str:
    return out_prefix + ".verify.json"


def _slabs(shape: tuple[int, ...], order: str, slab_points: int):
    axis = len(shape) - 1 if order == "F" else 0
    per_layer = int(np.prod(shape)) // shape[axis]
    thick = max(1, slab_points // per_layer)
    for start in range(0, shape[axis], thick):
        sl = [slice(None)] * len(shape)
        sl[axis] = slice(start, min(start + thick, shape[axis]))
        yield tuple(sl)


def _merge_counts(total: dict, part: dict) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def _read_conformation(mm: dict, sl, job: TensorJob) -> tuple[dict, dict, dict]:
    """One slab of the inputs as float64 conformation -> (C, raw input slab, counts)."""
    raw = {c: np.array(m[sl], dtype=np.float64) for c, m in mm.items()}
    for c, a in raw.items():
        if not np.isfinite(a).all():
            raise ValueError(f"component {c} has non-finite values ({job.sources[c].path})")
    if job.quantity == "stress":
        C, counts = cf.stress_to_conformation(raw, job.modulus, job.model)
        return C, raw, counts
    return raw, raw, {}


def _to_output(Cr: dict, y: dict, p: cf.Plan, output: str, modulus: Optional[float]) -> dict:
    if output == "conformation":
        return Cr
    return cf.conformation_to_stress(Cr, modulus, cf.reconstructed_f(Cr, y, p))


def _open_inputs(job: TensorJob) -> dict:
    return {c: open_array(src.path, job.layout, src.index) for c, src in job.sources.items()}


def compress_tensor(
    out_prefix: str,
    job: TensorJob,
    verify: bool = False,
    slab_points: int = SLAB_POINTS,
    progress: Optional[Callable[[str], None]] = None,
) -> tuple[TensorMetadata, Optional[dict]]:
    """Transform and compress one snapshot. Writes <prefix>.<field><ext> (+ sidecars), then
    <prefix>.tensor.json; with verify also <prefix>.verify.json. Returns (group, report)."""
    say = progress or (lambda msg: None)
    p, eps = check_settings(job)
    check_inputs(job)
    mode = job.mode
    codec_version = get_codec(job.codec).version()
    layout = job.layout

    say("checksumming inputs")
    checksums = {os.path.abspath(path): checksum_file(path) for path in sorted({s.path for s in job.sources.values()})}

    mm = _open_inputs(job)
    y = {f.name: np.empty(layout.shape, dtype=np.float64, order=layout.order) for f in p.fields}
    counts: dict = {}
    stats = {"min_diagonal": np.inf}
    if job.quantity == "stress":
        stats["min_A_diagonal"] = np.inf
    if p.model.finite and set(cf.DIAG) <= set(p.components):
        stats["max_trace_over_L2"] = -np.inf

    say(f"transforming: {p.describe()}")
    with np.errstate(**cf.ERRSTATE):
        for sl in _slabs(layout.shape, layout.order, slab_points):
            C, raw, c_counts = _read_conformation(mm, sl, job)
            _merge_counts(counts, c_counts)
            ys, t_counts = cf.forward(C, p)
            _merge_counts(counts, t_counts)
            for name, a in ys.items():
                y[name][sl] = a
            diags = [c for c in cf.DIAG if c in C]
            if diags:
                stats["min_diagonal"] = min(stats["min_diagonal"], min(float(C[c].min()) for c in diags))
            if "min_A_diagonal" in stats and diags:
                stats["min_A_diagonal"] = min(stats["min_A_diagonal"],
                                              min(float(raw[c].min()) / job.modulus + 1.0 for c in diags))
            if "max_trace_over_L2" in stats:
                tr = (C["xx"] + C["yy"] + C["zz"]).max() / p.model.L2
                stats["max_trace_over_L2"] = max(stats["max_trace_over_L2"], float(tr))
    stats = {k: v for k, v in stats.items() if np.isfinite(v)}

    group_path = tensor_metadata_path(out_prefix)
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    if os.path.exists(group_path):
        os.remove(group_path)

    transformed_errors: dict = {}
    fields_meta = []
    group_name = os.path.basename(group_path)
    for f in p.fields:
        out = field_path(out_prefix, f.name, job.codec)
        say(f"compressing {f.name} (eps {eps[f.name]:.4g})")
        meta = compress_array(
            y[f.name], out, job.codec, mode, eps[f.name], order=layout.order,
            notes=f"transformed field {f.name} of tensor group {group_name}; reconstruct with tensor-decompress",
        )
        with open(out, "rb") as fh:
            data = fh.read()
        fields_meta.append(TensorField(
            f.name, f.transform, eps[f.name], f.deps, os.path.basename(out),
            checksum_file(out), len(data),
        ))
        if verify:
            rec = decompress_bytes(data, meta)
            transformed_errors[f.name] = float(np.abs(rec - y[f.name]).max())
            y[f.name][...] = rec
        del data

    group = TensorMetadata(
        format_version=TENSOR_FORMAT_VERSION,
        input=job.quantity,
        model=job.model.kind,
        L2=job.model.L2,
        peterlin=job.model.peterlin,
        modulus=job.modulus,
        shape=tuple(layout.shape),
        dtype=np.dtype(layout.dtype).name,
        order=layout.order,
        arrays_per_file=layout.arrays_per_file,
        trailer_bytes=layout.trailer_bytes,
        sources={c: {"path": os.path.abspath(s.path), "index": s.index} for c, s in sorted(job.sources.items())},
        source_checksums=checksums,
        tol=job.tol,
        codec=job.codec,
        mode=mode,
        codec_version=codec_version,
        diag_mode=job.diag_mode,
        use_matrix_log=job.use_matrix_log,
        trace_field=job.trace_field,
        trace_correction=job.trace_correction,
        constants=dict(cf.CONSTANTS),
        plan=dict(p.paths),
        fields=fields_meta,
        counts=counts,
        input_stats=stats,
        original_bytes=len(p.components) * layout.array_nbytes,
    )
    group.to_json(group_path)

    report = None
    if verify:
        say("verifying")
        report = _verify(job, p, eps, y, mm, transformed_errors, group, slab_points)
        atomic_write_bytes(report_path(out_prefix), json.dumps(report, indent=2).encode())
    return group, report


def _verify(job, p, eps, yrec, mm, transformed_errors, group, slab_points) -> dict:
    """Invert the decoded fields slab by slab and check every guarantee against the originals."""
    metrics: dict = {}
    violations: dict = {}
    c_stats = {c: RunningErrorStats() for c in p.components}
    out_stats = {c: RunningErrorStats() for c in p.components} if job.quantity == "stress" else None
    max_over_G = {c: 0.0 for c in p.components}
    out_dtype = np.dtype(job.layout.dtype)
    with np.errstate(**cf.ERRSTATE):
        for sl in _slabs(job.layout.shape, job.layout.order, slab_points):
            C, raw, _ = _read_conformation(mm, sl, job)
            ys = {name: a[sl] for name, a in yrec.items()}
            Cr, trCr = cf.inverse(ys, p)
            m, v = cf.measure(C, Cr, trCr, p)
            for k, val in m.items():
                metrics[k] = max(metrics.get(k, 0.0), val)
            _merge_counts(violations, v)
            for c in p.components:
                c_stats[c].update(C[c], Cr[c])
            if out_stats is not None:
                tau_r = _to_output(Cr, ys, p, "stress", job.modulus)
                for c in p.components:
                    rec = tau_r[c].astype(out_dtype)
                    out_stats[c].update(raw[c], rec)
                    max_over_G[c] = max(max_over_G[c], float(np.abs(rec - raw[c]).max()) / job.modulus)

    b = cf.bounds(p, eps)
    checks = {k: {"value": metrics[k], "bound": b[k], "passed": metrics[k] <= b[k] + cf.ROUNDING} for k in b}
    transformed = {
        name: {"eps": eps[name], "max_abs_error": err, "passed": err <= eps[name]}
        for name, err in transformed_errors.items()
    }
    passed = (
        all(t["passed"] for t in transformed.values())
        and all(ch["passed"] for ch in checks.values())
        and all(n == 0 for n in violations.values())
    )
    total = sum(f.compressed_bytes for f in group.fields)
    report = {
        "passed": passed,
        "tol": job.tol,
        "plan": p.describe(),
        "codec": job.codec,
        "mode": job.mode,
        "transformed": transformed,
        "bounds": checks,
        "structure_violations": violations,
        "input_counts": group.counts,
        "conformation_error_stats": {c: s.result() for c, s in c_stats.items()},
        "original_bytes": group.original_bytes,
        "compressed_bytes": total,
        "compression_ratio": group.original_bytes / total,
    }
    if out_stats is not None:
        report["stress_error_stats"] = {
            c: {**s.result(), "max_abs_error_over_modulus": max_over_G[c]} for c, s in out_stats.items()
        }
    return report


# ---------------------------------------------------------------------------
# decompression
# ---------------------------------------------------------------------------


def load_group(group_path: str) -> tuple[TensorMetadata, cf.Plan, dict]:
    """Read a group file and check it against the routing, the field sidecars and the field files."""
    g = TensorMetadata.from_json(group_path)
    if g.constants != cf.CONSTANTS:
        raise ValueError(f"{group_path}: transform constants {g.constants} differ from this version's {cf.CONSTANTS}")
    model = cf.Model(g.model, g.L2, g.peterlin)
    p = cf.plan(g.sources, model, g.diag_mode, g.use_matrix_log, g.trace_field, g.trace_correction)
    eps = cf.field_eps(p, g.tol)
    expected = [(f.name, f.transform, f.deps, eps[f.name]) for f in p.fields]
    recorded = [(f.name, f.transform, f.deps, f.eps) for f in g.fields]
    if expected != recorded or g.plan != p.paths:
        raise ValueError(f"{group_path}: recorded fields/plan do not match the routing for its settings")
    if g.input == "stress" and (g.modulus is None or not g.modulus > 0):
        raise ValueError(f"{group_path}: stress group without a positive modulus")
    base = os.path.dirname(os.path.abspath(group_path))
    for f in g.fields:
        path = os.path.join(base, f.file)
        side = FieldMetadata.from_json(metadata_path_for(path))
        if (side.shape, side.dtype, side.codec, side.mode, side.param) != (g.shape, "float64", g.codec, g.mode, f.eps):
            raise ValueError(f"{path}: sidecar does not match group file {group_path}")
        if checksum_file(path) != f.sha256:
            raise ValueError(f"{path}: checksum differs from the one recorded in {group_path}")
    return g, p, eps


def output_paths(group_path: str, out_dir: str, g: TensorMetadata, output: str) -> dict:
    stem = os.path.basename(group_path)
    stem = stem[: -len(".tensor.json")] if stem.endswith(".tensor.json") else stem
    prefix = "tau" if output == "stress" else "C"
    return {c: os.path.join(out_dir, f"{stem}.{prefix}_{c}.bin") for c in cf.canonical(g.sources)}


def decompress_tensor(
    group_path: str,
    out_dir: str,
    output: Optional[str] = None,
    slab_points: int = SLAB_POINTS,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Decode a group and write one raw file per original component (input dtype and order).

    output: "stress" or "conformation"; default the quantity that was compressed.
    Returns {component: path written}.
    """
    say = progress or (lambda msg: None)
    g, p, _ = load_group(group_path)
    output = output or g.input
    if output not in QUANTITIES:
        raise ValueError(f"unknown output quantity {output!r}; choose from {', '.join(QUANTITIES)}")
    if output == "stress" and g.input != "stress":
        raise ValueError("this group holds conformation input; stress output needs a modulus, which it lacks")
    paths = output_paths(group_path, out_dir, g, output)
    for c, path in paths.items():
        for src in g.sources.values():
            if os.path.abspath(path) == src["path"] or (
                os.path.exists(path) and os.path.exists(src["path"]) and os.path.samefile(path, src["path"])
            ):
                raise ValueError(f"refusing to overwrite source file {src['path']}")

    base = os.path.dirname(os.path.abspath(group_path))
    y = {}
    for f in g.fields:
        path = os.path.join(base, f.file)
        say(f"decompressing {f.name}")
        with open(path, "rb") as fh:
            y[f.name] = decompress_bytes(fh.read(), FieldMetadata.from_json(metadata_path_for(path)))

    os.makedirs(out_dir, exist_ok=True)
    dtype = np.dtype(g.dtype)
    say(f"inverting: {p.describe()}")
    with ExitStack() as stack, np.errstate(**cf.ERRSTATE):
        files = {c: stack.enter_context(atomic_writer(path)) for c, path in paths.items()}
        for sl in _slabs(g.shape, g.order, slab_points):
            ys = {name: a[sl] for name, a in y.items()}
            Cr, _ = cf.inverse(ys, p)
            out = _to_output(Cr, ys, p, output, g.modulus)
            for c, fh in files.items():
                fh.write(out[c].astype(dtype).ravel(order=g.order).tobytes())
    return paths
