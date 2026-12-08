"""Transforms for lossy compression of the polymer conformation tensor C (and stress tau).

The maths, routing and error bounds follow the transform-then-compress design: each field is
mapped so that an absolute error bound eps on the transformed field becomes a relative or
structure-preserving error on C. Path names (A-F) refer to that design:

    A  matrix log of the full tensor (all 6 components)          fields psi_xx .. psi_yz
    B  log of a diagonal                                          log_xx
    C  atanh of the correlation coefficient, both diagonals known atanh_r_xy
    D  scaled asinh of an off-diagonal                            asinh_xy
    E  logit(trC/L2) trace field (FENE-P)                         trace_u
    F  trace + additive log-ratio composition of 3 diagonals      trace_u, alr_xx, alr_yy

Stress is tau = G (f(C) C - I) with f = 1 (Oldroyd-B), L2/(L2 - trC) or (L2 - 3)/(L2 - trC).

Everything works on dicts of same-shape float64 arrays keyed by component (xx, yy, zz, xy, xz,
yz) or field name, and is pointwise, so callers can process any slab of the grid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

DIAG = ("xx", "yy", "zz")
OFFDIAG = ("xy", "xz", "yz")
ALL6 = DIAG + OFFDIAG
PAIR = {"xy": ("xx", "yy"), "xz": ("xx", "zz"), "yz": ("yy", "zz")}
IDX = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}

EIG_FLOOR_REL = 1e-12
DIAG_FLOOR = 1e-12
R_MAX = 1.0 - 1e-12
X_MAX = 1.0 - 1e-12
TRACE_BUDGET_SHARE = 1.0 / 3.0
ASINH_SCALE = 1.0
ALR_REF = "zz"
# floating-point conditions that must never pass silently (underflow to 0 is harmless)
ERRSTATE = dict(over="raise", invalid="raise", divide="raise", under="ignore")
ROUNDING = 1e-12  # slack for float64 rounding when checking bounds that are exact in theory

CONSTANTS = {
    "eig_floor_rel": EIG_FLOOR_REL,
    "diag_floor": DIAG_FLOOR,
    "r_max": R_MAX,
    "x_max": X_MAX,
    "trace_budget_share": TRACE_BUDGET_SHARE,
    "asinh_scale": ASINH_SCALE,
    "alr_ref": ALR_REF,
}

MODELS = ("fene-p", "oldroyd-b")
PETERLIN_FORMS = ("L2", "L2-3")
DIAG_MODES = ("auto", "independent", "trace-comp")


def canonical(components) -> tuple[str, ...]:
    comps = set(components)
    unknown = comps - set(ALL6)
    if unknown:
        raise ValueError(f"unknown component(s) {sorted(unknown)}; choose from {', '.join(ALL6)}")
    if not comps:
        raise ValueError("no components given")
    return tuple(c for c in ALL6 if c in comps)


# ---------------------------------------------------------------------------
# model and stress <-> conformation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    kind: str
    L2: Optional[float] = None
    peterlin: Optional[str] = None

    def __post_init__(self):
        if self.kind == "fene-p":
            if self.L2 is None or not self.L2 > 3:
                raise ValueError(f"FENE-P needs L2 > 3, got {self.L2}")
            if self.peterlin not in PETERLIN_FORMS:
                raise ValueError(f"peterlin must be one of {PETERLIN_FORMS}, got {self.peterlin!r}")
        elif self.kind == "oldroyd-b":
            if self.L2 is not None or self.peterlin is not None:
                raise ValueError("Oldroyd-B takes no L2 or peterlin form")
        else:
            raise ValueError(f"unknown model {self.kind!r}; choose from {', '.join(MODELS)}")

    @property
    def finite(self) -> bool:
        return self.kind == "fene-p"

    @property
    def _numerator(self) -> float:
        return self.L2 if self.peterlin == "L2" else self.L2 - 3.0


def peterlin_f(trC, model: Model):
    if not model.finite:
        return np.ones_like(trC)
    return model._numerator / (model.L2 - trC)


def peterlin_f_from_u(u, model: Model):
    """f from the logit trace u = log(trC / (L2 - trC)): L2/(L2 - trC) = 1 + e^u, no cancellation."""
    return (model._numerator / model.L2) * (1.0 + np.exp(u))


def stress_to_conformation(tau: dict, G: float, model: Model) -> tuple[dict, dict]:
    """Exact inverse of tau = G (f(C) C - I). Returns (C, counts).

    With A = I + tau/G = f C, the trace gives f in closed form: L2 form f = 1 + trA/L2,
    L2-3 form f = (L2 - 3 + trA)/L2. FENE-P therefore needs all three diagonals.
    """
    A = {c: tau[c] / G + 1.0 if c in DIAG else tau[c] / G for c in tau}
    counts = {"nonpositive_A_diag": int(sum(int((A[c] <= 0).sum()) for c in DIAG if c in A))}
    if not model.finite:
        return A, counts
    missing = [c for c in DIAG if c not in A]
    if missing:
        raise ValueError(f"FENE-P stress inversion needs all three diagonals; missing {missing}")
    trA = A["xx"] + A["yy"] + A["zz"]
    f = (model._numerator + trA) / model.L2
    bad = int((f <= 0).sum())
    if bad:
        raise ValueError(
            f"{bad} point(s) give a non-positive Peterlin factor (trA <= -L2); "
            f"check --modulus, --L2 and --peterlin"
        )
    return {c: A[c] / f for c in A}, counts


def conformation_to_stress(C: dict, G: float, f) -> dict:
    return {c: G * (f * C[c] - 1.0) if c in DIAG else G * f * C[c] for c in C}


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------


def fwd_log(Cii):
    bad = Cii < DIAG_FLOOR
    return np.log(np.maximum(Cii, DIAG_FLOOR)), int(bad.sum())


def inv_log(y):
    return np.exp(y)


def fwd_corr(Cij, Cii, Cjj):
    r = Cij / np.sqrt(np.maximum(Cii, DIAG_FLOOR) * np.maximum(Cjj, DIAG_FLOOR))
    bad = np.abs(r) > R_MAX
    return np.arctanh(np.clip(r, -R_MAX, R_MAX)), int(bad.sum())


def inv_corr(z, Cii, Cjj):
    return np.tanh(z) * np.sqrt(Cii * Cjj)


def fwd_asinh(Cij, s=ASINH_SCALE):
    return np.arcsinh(Cij / s)


def inv_asinh(y, s=ASINH_SCALE):
    return s * np.sinh(y)


def assemble(comps: dict) -> np.ndarray:
    shape = comps["xx"].shape
    M = np.empty(shape + (3, 3), dtype=np.float64)
    for c, (i, j) in IDX.items():
        M[..., i, j] = comps[c]
        M[..., j, i] = comps[c]
    return M


def _split(M: np.ndarray) -> dict:
    return {c: np.ascontiguousarray(M[..., i, j]) for c, (i, j) in IDX.items()}


def _eig_floor(w):
    return EIG_FLOOR_REL * np.maximum(1.0, w[..., -1:])


def fwd_matlog(C: dict):
    w, R = np.linalg.eigh(assemble(C))
    floor = _eig_floor(w)
    bad = int((w < floor).any(axis=-1).sum())
    logw = np.log(np.maximum(w, floor))
    return _split((R * logw[..., None, :]) @ np.swapaxes(R, -1, -2)), bad


def inv_matlog(psi: dict) -> dict:
    w, R = np.linalg.eigh(assemble(psi))
    return _split((R * np.exp(w)[..., None, :]) @ np.swapaxes(R, -1, -2))


def fwd_trace(trC, model: Model):
    """u = logit(trC/L2) for FENE-P, log trC otherwise. Returns (u, n_clipped)."""
    if not model.finite:
        bad = trC < DIAG_FLOOR
        return np.log(np.maximum(trC, DIAG_FLOOR)), int(bad.sum())
    x = trC / model.L2
    lo = DIAG_FLOOR / model.L2
    bad = (x < lo) | (x > X_MAX)
    x = np.clip(x, lo, X_MAX)
    return np.log(x) - np.log1p(-x), int(bad.sum())


def inv_trace(u, model: Model):
    if not model.finite:
        return np.exp(u)
    return model.L2 / (1.0 + np.exp(-u))


def fwd_trace_comp(Cxx, Cyy, Czz, model: Model):
    """Three diagonals -> (u, v1, v2, n_floored, n_clipped); alr reference zz."""
    n_floor = int(sum(int((c < DIAG_FLOOR).sum()) for c in (Cxx, Cyy, Czz)))
    d = [np.maximum(c, DIAG_FLOOR) for c in (Cxx, Cyy, Czz)]
    u, n_clip = fwd_trace(d[0] + d[1] + d[2], model)
    lz = np.log(d[2])
    return u, np.log(d[0]) - lz, np.log(d[1]) - lz, n_floor, n_clip


def inv_trace_comp(u, v1, v2, model: Model):
    """-> (Cxx, Cyy, Czz, trC); a stable softmax over (v1, v2, 0) splits the decoded trace."""
    trC = inv_trace(u, model)
    m = np.maximum(np.maximum(v1, v2), 0.0)
    e1, e2, e3 = np.exp(v1 - m), np.exp(v2 - m), np.exp(-m)
    s = e1 + e2 + e3
    return trC * e1 / s, trC * e2 / s, trC * e3 / s, trC


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    name: str
    transform: str  # matlog | log | trace_comp_u | trace_comp_v | trace | atanh_corr | asinh
    deps: tuple[str, ...] = ()  # components decoded before this field can be inverted


@dataclass(frozen=True)
class Plan:
    components: tuple[str, ...]
    model: Model
    paths: dict  # component -> matlog | trace_comp | log | atanh_corr | asinh
    trace_field: bool
    trace_correction: bool
    fields: tuple[Field, ...]  # in decode order

    @property
    def diag_path(self) -> Optional[str]:
        return next((self.paths[c] for c in DIAG if c in self.paths), None)

    @property
    def has_trace_u(self) -> bool:
        return any(f.name == "trace_u" for f in self.fields)

    def describe(self) -> str:
        groups: dict[str, list[str]] = {}
        for c in self.components:
            groups.setdefault(self.paths[c], []).append(c)
        parts = [f"{p}({','.join(cs)})" for p, cs in groups.items()]
        if self.trace_field:
            parts.append("trace field")
        if self.trace_correction:
            parts.append("trace correction")
        return " + ".join(parts)


def plan(
    components,
    model: Model,
    diag_mode: str = "auto",
    use_matrix_log: bool = True,
    trace_field: Optional[bool] = None,
    trace_correction: Optional[bool] = None,
) -> Plan:
    """Route the available components to transforms.

    Defaults: matrix log when all 6 exist; otherwise trace+composition for 3 diagonals with
    FENE-P (diag_mode auto) else log per diagonal; atanh correlation for an off-diagonal with
    both its diagonals, scaled asinh otherwise. The FENE-P trace field is on whenever all three
    diagonals exist and the trace is not already stored by trace+composition; trace correction
    is on when it accompanies the matrix log. An explicit setting that would have no effect on
    this component set raises ValueError instead of being ignored.
    """
    comps = canonical(components)
    if diag_mode not in DIAG_MODES:
        raise ValueError(f"unknown diag mode {diag_mode!r}; choose from {', '.join(DIAG_MODES)}")
    have = set(comps)
    diags = [c for c in DIAG if c in have]
    all_diags = len(diags) == 3

    if not use_matrix_log and have != set(ALL6):
        raise ValueError("disabling the matrix log has no effect: not all 6 components are present")
    matlog = use_matrix_log and have == set(ALL6)

    if diag_mode != "auto":
        if matlog:
            raise ValueError(f"diag mode {diag_mode!r} has no effect: the matrix log applies")
        if diag_mode == "trace-comp" and not all_diags:
            raise ValueError("diag mode 'trace-comp' needs all three diagonals")
        if diag_mode == "independent" and not diags:
            raise ValueError("diag mode 'independent' has no effect: no diagonal components")
    mode = diag_mode
    if mode == "auto":
        mode = "trace-comp" if model.finite else "independent"
    trace_comp = not matlog and mode == "trace-comp" and all_diags

    paths: dict[str, str] = {}
    if matlog:
        paths = {c: "matlog" for c in ALL6}
    else:
        for c in diags:
            paths[c] = "trace_comp" if trace_comp else "log"
        for c in OFFDIAG:
            if c in have:
                i, j = PAIR[c]
                paths[c] = "atanh_corr" if i in have and j in have else "asinh"

    trace_applies = model.finite and all_diags and not trace_comp
    if trace_field is None:
        trace_field = trace_applies
    elif not trace_applies:
        raise ValueError(
            "the trace field does not apply here (it needs FENE-P and all three diagonals, "
            "and is already stored by trace+composition)"
        )
    correction_applies = trace_field and matlog
    if trace_correction is None:
        trace_correction = correction_applies
    elif trace_correction and not correction_applies:
        raise ValueError("trace correction needs the matrix log together with the trace field")
    elif not trace_correction and not correction_applies:
        raise ValueError("disabling trace correction has no effect: it does not apply here")

    fields: list[Field] = []
    if matlog:
        fields += [Field(f"psi_{c}", "matlog") for c in ALL6]
    elif trace_comp:
        fields += [Field("trace_u", "trace_comp_u"), Field("alr_xx", "trace_comp_v"),
                   Field("alr_yy", "trace_comp_v")]
    else:
        fields += [Field(f"log_{c}", "log") for c in diags]
    if trace_field:
        fields.append(Field("trace_u", "trace"))
    for c in OFFDIAG:
        if paths.get(c) == "atanh_corr":
            fields.append(Field(f"atanh_r_{c}", "atanh_corr", PAIR[c]))
    for c in OFFDIAG:
        if paths.get(c) == "asinh":
            fields.append(Field(f"asinh_{c}", "asinh"))

    return Plan(comps, model, paths, bool(trace_field), bool(trace_correction), tuple(fields))


# ---------------------------------------------------------------------------
# tolerance -> eps
# ---------------------------------------------------------------------------


def eps_for(transform: str, tol: float) -> float:
    """Absolute bound on a transformed field for a target relative tolerance tol."""
    b = math.log1p(tol)
    if transform == "matlog":
        return b / 3.0
    if transform in ("log", "trace"):
        return b
    if transform == "trace_comp_u":
        return TRACE_BUDGET_SHARE * b
    if transform == "trace_comp_v":
        return (1.0 - TRACE_BUDGET_SHARE) * b / 2.0
    if transform == "atanh_corr":
        return b / 2.0
    if transform == "asinh":
        return tol
    raise ValueError(f"unknown transform {transform!r}")


def field_eps(p: Plan, tol: float) -> dict[str, float]:
    if not tol > 0:
        raise ValueError(f"tol must be > 0, got {tol}")
    return {f.name: eps_for(f.transform, tol) for f in p.fields}


# ---------------------------------------------------------------------------
# forward / inverse on a slab
# ---------------------------------------------------------------------------


def _add(counts: dict, key: str, n: int) -> None:
    counts[key] = counts.get(key, 0) + n


def forward(C: dict, p: Plan) -> tuple[dict, dict]:
    """Conformation components -> transformed fields, plus floor/clip counts."""
    out: dict = {}
    counts: dict = {}
    if p.diag_path == "matlog":
        psi, n = fwd_matlog(C)
        _add(counts, "floored_eigenvalues", n)
        out.update({f"psi_{c}": psi[c] for c in ALL6})
    elif p.diag_path == "trace_comp":
        u, v1, v2, nf, nc = fwd_trace_comp(C["xx"], C["yy"], C["zz"], p.model)
        _add(counts, "floored_diagonals", nf)
        _add(counts, "clipped_trace", nc)
        out.update({"trace_u": u, "alr_xx": v1, "alr_yy": v2})
    else:
        for c in DIAG:
            if c in C and p.paths.get(c) == "log":
                out[f"log_{c}"], n = fwd_log(C[c])
                _add(counts, "floored_diagonals", n)
    if p.trace_field:
        out["trace_u"], n = fwd_trace(C["xx"] + C["yy"] + C["zz"], p.model)
        _add(counts, "clipped_trace", n)
    for c in OFFDIAG:
        path = p.paths.get(c)
        if path == "atanh_corr":
            i, j = PAIR[c]
            out[f"atanh_r_{c}"], n = fwd_corr(C[c], C[i], C[j])
            _add(counts, f"clipped_r_{c}", n)
        elif path == "asinh":
            out[f"asinh_{c}"] = fwd_asinh(C[c])
    return out, counts


def inverse(y: dict, p: Plan) -> tuple[dict, Optional[np.ndarray]]:
    """Transformed fields -> (conformation components, decoded trace or None)."""
    C: dict = {}
    trC = None
    if p.diag_path == "matlog":
        C.update(inv_matlog({c: y[f"psi_{c}"] for c in ALL6}))
    elif p.diag_path == "trace_comp":
        C["xx"], C["yy"], C["zz"], trC = inv_trace_comp(y["trace_u"], y["alr_xx"], y["alr_yy"], p.model)
    else:
        for c in DIAG:
            if p.paths.get(c) == "log":
                C[c] = inv_log(y[f"log_{c}"])
    if p.trace_field:
        trC = inv_trace(y["trace_u"], p.model)
    if p.trace_correction:
        alpha = trC / (C["xx"] + C["yy"] + C["zz"])
        C = {c: alpha * v for c, v in C.items()}
    for c in OFFDIAG:
        path = p.paths.get(c)
        if path == "atanh_corr":
            i, j = PAIR[c]
            C[c] = inv_corr(y[f"atanh_r_{c}"], C[i], C[j])
        elif path == "asinh":
            C[c] = inv_asinh(y[f"asinh_{c}"])
    return {c: C[c] for c in p.components}, trC


def reconstructed_f(C: dict, y: dict, p: Plan):
    """Peterlin factor of a reconstruction: from the stored trace field when there is one."""
    if not p.model.finite:
        return 1.0
    if p.has_trace_u:
        return peterlin_f_from_u(y["trace_u"], p.model)
    return peterlin_f(C["xx"] + C["yy"] + C["zz"], p.model)


# ---------------------------------------------------------------------------
# guaranteed bounds and measured errors (verification)
# ---------------------------------------------------------------------------


def _diag_log_bound(p: Plan, eps: dict) -> float:
    """delta: bound on |d log Cii| of reconstructed diagonals."""
    if p.diag_path == "trace_comp":
        return eps["trace_u"] + 2.0 * eps["alr_xx"]
    return max(eps[f"log_{c}"] for c in DIAG if f"log_{c}" in eps)


def _corr_bound(e: float, d: float) -> float:
    """max over r in [0, 1) of ((1 - r^2) e + r d) e^(2e + d)."""
    peak = d if d >= 2.0 * e else e + d * d / (4.0 * e)
    return peak * math.exp(2.0 * e + d)


def bounds(p: Plan, eps: dict) -> dict[str, float]:
    """Guaranteed upper bound for every metric that measure() reports (counts must be 0)."""
    b: dict[str, float] = {}
    if p.diag_path == "matlog":
        ea = eps["psi_xx"]
        if p.trace_correction:
            ee = eps["trace_u"]
            b["matlog_max_rel_eigenvalue_error"] = math.expm1(ee + 6.0 * ea)
            alpha_hi = math.exp(ee + 3.0 * ea)
            b["matlog_max_rel_norm_error"] = alpha_hi * 3.0 * ea * math.exp(3.0 * ea) + math.expm1(ee + 3.0 * ea)
        else:
            b["matlog_max_rel_eigenvalue_error"] = math.expm1(3.0 * ea)
            b["matlog_max_rel_norm_error"] = 3.0 * ea * math.exp(3.0 * ea)
    elif p.diag_path == "trace_comp":
        eu, ev = eps["trace_u"], eps["alr_xx"]
        b["diag_max_rel_error"] = math.expm1(eu + 2.0 * ev)
        b["trace_comp_max_sum_mismatch"] = ROUNDING
    elif p.diag_path == "log":
        b["diag_max_rel_error"] = max(math.expm1(eps[f"log_{c}"]) for c in DIAG if f"log_{c}" in eps)
    if p.has_trace_u:
        b["trace_max_rel_error"] = math.expm1(eps["trace_u"])
        if p.model.finite:
            b["f_max_rel_error"] = math.expm1(eps["trace_u"])
    for c in OFFDIAG:
        path = p.paths.get(c)
        if path == "atanh_corr":
            e, d = eps[f"atanh_r_{c}"], _diag_log_bound(p, eps)
            b[f"corr_{c}_max_scaled_error"] = _corr_bound(e, d)
            b[f"corr_{c}_max_rel_minor_det_error"] = math.expm1(2.0 * e + 2.0 * d)
        elif path == "asinh":
            e = eps[f"asinh_{c}"]
            b[f"asinh_{c}_max_scaled_error"] = e * math.exp(e)
    return b


def _max(a) -> float:
    return float(a.max()) if a.size else 0.0


def measure(C: dict, Cr: dict, trCr, p: Plan) -> tuple[dict, dict]:
    """Errors of reconstruction Cr against the original C on one slab.

    Returns (metrics, counts). Points whose original values were floored or clipped by the
    forward transform are excluded from the metrics (they are counted at compression time);
    `counts` holds the structure violations that must be zero.
    """
    m: dict[str, float] = {}
    n: dict[str, int] = {}
    model = p.model
    trC = C["xx"] + C["yy"] + C["zz"] if all(c in C for c in DIAG) else None

    if p.diag_path == "matlog":
        lam = np.linalg.eigvalsh(assemble(C))
        lam_r = np.linalg.eigvalsh(assemble(Cr))
        ok = (lam >= _eig_floor(lam)).all(axis=-1)
        rel = np.abs(lam_r - lam) / np.where(ok[..., None], lam, 1.0)
        m["matlog_max_rel_eigenvalue_error"] = _max(rel[ok])
        dlam = np.abs(np.linalg.eigvalsh(assemble({c: Cr[c] - C[c] for c in ALL6}))).max(axis=-1)
        m["matlog_max_rel_norm_error"] = _max((dlam / np.where(ok, lam[..., -1], 1.0))[ok])
        n["matlog_nonpositive_eigenvalues"] = int((lam_r <= 0).any(axis=-1).sum())
    elif p.diag_path in ("trace_comp", "log"):
        rels = []
        for c in DIAG:
            if c in C:
                ok = C[c] >= DIAG_FLOOR
                rels.append(_max((np.abs(Cr[c] - C[c]) / np.where(ok, C[c], 1.0))[ok]))
                n[f"nonpositive_{c}"] = int((Cr[c] <= 0).sum())
        m["diag_max_rel_error"] = max(rels)
        if p.diag_path == "trace_comp":
            s = Cr["xx"] + Cr["yy"] + Cr["zz"]
            m["trace_comp_max_sum_mismatch"] = _max(np.abs(s - trCr) / trCr)

    if p.has_trace_u:
        ok = trC >= DIAG_FLOOR
        if model.finite:
            ok &= trC / model.L2 <= X_MAX
            n["trace_outside_0_L2"] = int(((trCr <= 0) | (trCr >= model.L2)).sum())
            f = peterlin_f(np.where(ok, trC, 1.0), model)
            fr = peterlin_f(np.where(ok, trCr, 1.0), model)
            m["f_max_rel_error"] = _max((np.abs(fr - f) / f)[ok])
        m["trace_max_rel_error"] = _max((np.abs(trCr - trC) / np.where(ok, trC, 1.0))[ok])

    for c in OFFDIAG:
        path = p.paths.get(c)
        if path == "atanh_corr":
            i, j = PAIR[c]
            ok = (C[i] >= DIAG_FLOOR) & (C[j] >= DIAG_FLOOR)
            scale = np.sqrt(np.where(ok, C[i] * C[j], 1.0))
            ok &= np.abs(C[c]) / scale <= R_MAX
            m[f"corr_{c}_max_scaled_error"] = _max((np.abs(Cr[c] - C[c]) / scale)[ok])
            det = C[i] * C[j] - C[c] ** 2
            det_r = Cr[i] * Cr[j] - Cr[c] ** 2
            m[f"corr_{c}_max_rel_minor_det_error"] = _max((np.abs(det_r - det) / np.where(ok, det, 1.0))[ok])
            n[f"corr_{c}_non_spd_minors"] = int(((det_r <= 0) | (Cr[i] <= 0) | (Cr[j] <= 0)).sum())
        elif path == "asinh":
            m[f"asinh_{c}_max_scaled_error"] = _max(
                np.abs(Cr[c] - C[c]) / np.sqrt(ASINH_SCALE ** 2 + C[c] ** 2)
            )
    return m, n
