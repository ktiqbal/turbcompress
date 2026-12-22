import itertools
import math

import numpy as np
import pytest

from turbcompress import conformation as cf
from turbcompress.conformation import ALL6, DIAG, OFFDIAG, Model

FENE = Model("fene-p", 1e5, "L2")
OLDB = Model("oldroyd-b")
SLACK = cf.ROUNDING


def _split(M):
    return {c: M[:, i, j].copy() for c, (i, j) in cf.IDX.items()}


def spd_sample(n, L2=None, seed=0, identity_frac=0.1):
    """Random SPD tensors: random rotations, log-uniform eigenvalues in [1e-2, 1e5], some exact I.

    With L2, half the sample has trC within 1e-6..1e-1 of L2 and half near equilibrium.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    lam = 10 ** rng.uniform(-2, 5, (n, 3))
    if L2 is not None:
        near_limit = L2 * (1 - 10 ** rng.uniform(-6, -1, (n, 1)))
        near_eq = 10 ** rng.uniform(-1.5, 1.5, (n, 1))
        lam = lam / lam.sum(1, keepdims=True) * np.where(rng.random((n, 1)) < 0.5, near_limit, near_eq)
    M = (Q * lam[:, None, :]) @ Q.transpose(0, 2, 1)
    M[: int(n * identity_frac)] = np.eye(3)
    return _split(M)


def _noisy(y, eps, seed=1, at_bound=False):
    rng = np.random.default_rng(seed)
    if at_bound:
        return {k: v + eps[k] * rng.choice([-1.0, 1.0], v.shape) for k, v in y.items()}
    return {k: v + rng.uniform(-eps[k], eps[k], v.shape) for k, v in y.items()}


def _roundtrip(C, p, eps, **kw):
    with np.errstate(**cf.ERRSTATE):
        y, counts = cf.forward(C, p)
        Cr, trCr = cf.inverse(_noisy(y, eps, **kw), p)
    return y, counts, Cr, trCr


# ---------------------------------------------------------------------------
# stress <-> conformation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [Model("fene-p", 20.0, "L2"), Model("fene-p", 20.0, "L2-3"), OLDB])
def test_stress_inversion_is_exact(model):
    C = spd_sample(2000, identity_frac=0.05)
    if model.finite:
        tr = C["xx"] + C["yy"] + C["zz"]
        target = model.L2 * np.random.default_rng(5).uniform(0.01, 0.999, tr.shape)
        C = {k: v * target / tr for k, v in C.items()}
    G = 2.2e-6
    f = cf.peterlin_f(C["xx"] + C["yy"] + C["zz"], model)
    tau = cf.conformation_to_stress(C, G, f)
    C2, counts = cf.stress_to_conformation(tau, G, model)
    for c in ALL6:
        np.testing.assert_allclose(C2[c], C[c], rtol=1e-11, atol=1e-11 * np.abs(C[c]).max())
    assert counts == {"nonpositive_A_diag": 0}


def test_peterlin_forms_differ_and_match_definitions():
    C = {c: np.array([v]) for c, v in zip(ALL6, (5.0, 4.0, 3.0, 1.0, 0.5, 0.2))}
    tr = 12.0
    for form, num in (("L2", 20.0), ("L2-3", 17.0)):
        model = Model("fene-p", 20.0, form)
        assert cf.peterlin_f(np.array([tr]), model)[0] == pytest.approx(num / (20.0 - tr))
        tau = {"xx": np.array([1.0]), "yy": np.array([2.0]), "zz": np.array([0.5]), "xy": np.array([0.3])}
        Cm, _ = cf.stress_to_conformation(tau, 1.0, model)
        f = cf.peterlin_f(Cm["xx"] + Cm["yy"] + Cm["zz"], model)
        back = cf.conformation_to_stress(Cm, 1.0, f)
        for c in tau:
            assert back[c][0] == pytest.approx(tau[c][0], rel=1e-13)
    a, _ = cf.stress_to_conformation(tau, 1.0, Model("fene-p", 20.0, "L2"))
    b, _ = cf.stress_to_conformation(tau, 1.0, Model("fene-p", 20.0, "L2-3"))
    assert abs(a["xx"][0] - b["xx"][0]) > 1e-3


def test_oldroyd_b_inversion_is_componentwise():
    tau = {"xy": np.array([0.4])}
    C, _ = cf.stress_to_conformation(tau, 0.5, OLDB)
    assert C["xy"][0] == pytest.approx(0.8)


def test_fene_p_stress_inversion_needs_all_diagonals():
    tau = {c: np.zeros(3) for c in ("xx", "yy", "xy")}
    with pytest.raises(ValueError, match="missing.*zz"):
        cf.stress_to_conformation(tau, 1.0, FENE)


def test_stress_inversion_rejects_nonpositive_peterlin_factor():
    tau = {c: np.array([-50.0]) if c in DIAG else np.array([0.0]) for c in ALL6}
    with pytest.raises(ValueError, match="non-positive Peterlin"):
        cf.stress_to_conformation(tau, 1.0, Model("fene-p", 20.0, "L2"))


def test_stress_inversion_counts_nonpositive_A_diagonals():
    tau = {"xx": np.array([-2.0, 1.0]), "yy": np.array([1.0, 1.0]), "zz": np.array([1.0, 1.0])}
    _, counts = cf.stress_to_conformation(tau, 1.0, Model("fene-p", 100.0, "L2"))
    assert counts["nonpositive_A_diag"] == 1


@pytest.mark.parametrize("form", ["L2", "L2-3"])
def test_peterlin_f_from_u_is_accurate_near_limit(form):
    model = Model("fene-p", 3600.0, form)
    gap = np.array([1e-6, 1e-3, 1.0, 3000.0])
    u = np.log((model.L2 - gap) / gap)
    exact = (model.L2 if form == "L2" else model.L2 - 3) / gap
    np.testing.assert_allclose(cf.peterlin_f_from_u(u, model), exact, rtol=1e-9)


def test_model_validation():
    with pytest.raises(ValueError):
        Model("fene-p", None, "L2")
    with pytest.raises(ValueError):
        Model("fene-p", 3.0, "L2")
    with pytest.raises(ValueError):
        Model("fene-p", 100.0, "L3")
    with pytest.raises(ValueError):
        Model("oldroyd-b", 100.0)
    with pytest.raises(ValueError):
        Model("giesekus")


# ---------------------------------------------------------------------------
# exact round trips (no noise)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("comps,model,diag_mode", [
    (ALL6, FENE, "auto"),
    (ALL6, OLDB, "auto"),
    (("xx", "yy", "zz", "yz"), FENE, "auto"),
    (("xx", "yy", "zz", "xy"), FENE, "independent"),
    (("xx", "yy", "xy"), OLDB, "auto"),
    (("xx", "xz"), OLDB, "auto"),
])
def test_exact_roundtrip(comps, model, diag_mode):
    C = spd_sample(5000, L2=model.L2)
    C = {c: C[c] for c in comps}
    p = cf.plan(comps, model, diag_mode)
    with np.errstate(**cf.ERRSTATE):
        y, _ = cf.forward(C, p)
        Cr, _ = cf.inverse(y, p)
    if p.diag_path == "matlog":
        M, Mr = cf.assemble(C), cf.assemble(Cr)
        err = np.linalg.norm(Mr - M, 2, axis=(-2, -1)) / np.linalg.norm(M, 2, axis=(-2, -1))
        assert err.max() < 1e-12
        return
    for c in comps:
        if c in DIAG:
            scale = C[c]
        elif p.paths[c] == "atanh_corr":
            scale = np.sqrt(C[cf.PAIR[c][0]] * C[cf.PAIR[c][1]])
        else:
            scale = np.sqrt(1 + C[c] ** 2)
        assert (np.abs(Cr[c] - C[c]) / scale).max() < 1e-12, c


def test_identity_maps_to_zero():
    C = {c: np.full(10, 1.0 if c in DIAG else 0.0) for c in ALL6}
    for model in (FENE, OLDB):
        y, counts = cf.forward(C, cf.plan(ALL6, model))
        for c in ALL6:
            np.testing.assert_array_equal(y[f"psi_{c}"], 0.0)
        Cr, _ = cf.inverse(y, cf.plan(ALL6, model))
        for c in ALL6:
            np.testing.assert_allclose(Cr[c], C[c], atol=1e-15)
    y, _ = cf.forward({c: C[c] for c in DIAG}, cf.plan(DIAG, OLDB))
    for c in DIAG:
        np.testing.assert_array_equal(y[f"log_{c}"], 0.0)


# ---------------------------------------------------------------------------
# bounds under injected noise (+-eps) and the tol -> eps mapping
# ---------------------------------------------------------------------------


def _independent_metrics(C, Cr, trCr, p):
    """Errors computed directly, without measure(), to cross-check it."""
    out = {}
    if p.diag_path == "matlog":
        lam = np.linalg.eigvalsh(cf.assemble(C))
        lam_r = np.linalg.eigvalsh(cf.assemble(Cr))
        out["matlog_max_rel_eigenvalue_error"] = (np.abs(lam_r - lam) / lam).max()
        out["nonpositive"] = int((lam_r <= 0).sum())
    elif p.diag_path is not None:
        out["diag_max_rel_error"] = max((np.abs(Cr[c] - C[c]) / C[c]).max() for c in DIAG if c in C)
    for c in OFFDIAG:
        if p.paths.get(c) == "atanh_corr":
            i, j = cf.PAIR[c]
            out[f"corr_{c}_max_scaled_error"] = (np.abs(Cr[c] - C[c]) / np.sqrt(C[i] * C[j])).max()
            out[f"corr_{c}_non_spd"] = int((Cr[i] * Cr[j] - Cr[c] ** 2 <= 0).sum())
        elif p.paths.get(c) == "asinh":
            out[f"asinh_{c}_max_scaled_error"] = (np.abs(Cr[c] - C[c]) / np.sqrt(1 + C[c] ** 2)).max()
    if p.has_trace_u:
        trC = C["xx"] + C["yy"] + C["zz"]
        out["trace_max_rel_error"] = (np.abs(trCr - trC) / trC).max()
        if p.model.finite:
            out["f_max_rel_error"] = (np.abs((p.model.L2 - trC) / (p.model.L2 - trCr) - 1)).max()
            out["trace_ge_L2"] = int((trCr >= p.model.L2).sum())
    return out


SCENARIOS = [
    (ALL6, FENE, "auto"),
    (ALL6, OLDB, "auto"),
    (("xx", "yy", "zz", "yz"), FENE, "auto"),           # F + C
    (("xx", "yy", "zz", "xy", "xz"), FENE, "independent"),  # B x3 + E + C
    (("xx", "yy", "zz"), FENE, "auto"),                 # F
    (("xx", "yy", "xy"), OLDB, "auto"),                 # B + C
    (("xx", "xy"), FENE, "auto"),                       # B + D
    (("xy", "yz"), OLDB, "auto"),                       # D
]


@pytest.mark.parametrize("tol", [1e-3, 1e-2])
@pytest.mark.parametrize("comps,model,diag_mode", SCENARIOS)
@pytest.mark.parametrize("at_bound", [False, True])
def test_bounds_hold_under_injected_noise(comps, model, diag_mode, tol, at_bound):
    C = spd_sample(20000, L2=model.L2)
    C = {c: C[c] for c in comps}
    p = cf.plan(comps, model, diag_mode)
    eps = cf.field_eps(p, tol)
    _, counts, Cr, trCr = _roundtrip(C, p, eps, at_bound=at_bound)
    assert all(v == 0 for v in counts.values())

    metrics, violations = cf.measure(C, Cr, trCr, p)
    b = cf.bounds(p, eps)
    assert set(metrics) == set(b)
    for k, v in metrics.items():
        assert v <= b[k] + SLACK, (k, v, b[k])
    assert all(v == 0 for v in violations.values()), violations

    direct = _independent_metrics(C, Cr, trCr, p)
    for k, v in direct.items():
        if k in metrics:
            assert v == pytest.approx(metrics[k], rel=1e-6, abs=1e-15), k
        else:
            assert v == 0, k


@pytest.mark.parametrize("tol", [1e-3, 1e-2])
@pytest.mark.parametrize("comps,model,diag_mode", [
    (("xx", "yy", "xy"), OLDB, "auto"),
    (("xx", "yy", "zz", "xy"), FENE, "auto"),
    (("xx", "yy", "zz", "xy"), FENE, "independent"),
])
def test_user_tolerance_mapping(comps, model, diag_mode, tol):
    """With eps from field_eps, every diagonal is within tol and |dCij| <~ tol sqrt(CiiCjj)."""
    C = spd_sample(20000, L2=model.L2)
    C = {c: C[c] for c in comps}
    p = cf.plan(comps, model, diag_mode)
    _, _, Cr, trCr = _roundtrip(C, p, cf.field_eps(p, tol), at_bound=True)
    m, _ = cf.measure(C, Cr, trCr, p)
    assert m["diag_max_rel_error"] <= tol * (1 + 1e-9)
    d = math.log1p(tol)
    assert m["corr_xy_max_scaled_error"] <= d * math.exp(2 * d) + SLACK


@pytest.mark.parametrize("tol", [1e-3, 1e-2])
def test_trace_correction_bound_is_rigorous_and_makes_trace_exact(tol):
    C = spd_sample(20000, L2=FENE.L2)
    p = cf.plan(ALL6, FENE)
    eps = cf.field_eps(p, tol)
    _, _, Cr, trCr = _roundtrip(C, p, eps, at_bound=True)
    np.testing.assert_allclose(Cr["xx"] + Cr["yy"] + Cr["zz"], trCr, rtol=1e-13)
    m, _ = cf.measure(C, Cr, trCr, p)
    assert m["matlog_max_rel_eigenvalue_error"] <= (1 + tol) ** 3 - 1 + SLACK
    assert m["f_max_rel_error"] <= tol + SLACK


def test_eps_mapping_values():
    b = math.log1p(1e-3)
    assert cf.eps_for("matlog", 1e-3) == b / 3
    assert cf.eps_for("log", 1e-3) == b
    assert cf.eps_for("trace", 1e-3) == b
    assert cf.eps_for("trace_comp_u", 1e-3) == pytest.approx(b / 3)
    assert cf.eps_for("trace_comp_v", 1e-3) == pytest.approx(b / 3)
    assert cf.eps_for("atanh_corr", 1e-3) == b / 2
    assert cf.eps_for("asinh", 1e-3) == 1e-3
    with pytest.raises(ValueError):
        cf.field_eps(cf.plan(("xx",), OLDB), 0.0)


# ---------------------------------------------------------------------------
# edge cases
# ---------------------------------------------------------------------------


def test_near_singular_tensors_stay_spd():
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((2000, 3, 3)))
    lam = np.stack([np.full(2000, 1e-3), np.full(2000, 1.0), np.full(2000, 1e5)], 1)
    C = _split((Q * lam[:, None, :]) @ Q.transpose(0, 2, 1))
    p = cf.plan(ALL6, OLDB)
    eps = cf.field_eps(p, 1e-2)
    _, counts, Cr, trCr = _roundtrip(C, p, eps, at_bound=True)
    m, n = cf.measure(C, Cr, trCr, p)
    assert counts["floored_eigenvalues"] == 0 and n["matlog_nonpositive_eigenvalues"] == 0
    assert m["matlog_max_rel_eigenvalue_error"] <= cf.bounds(p, eps)["matlog_max_rel_eigenvalue_error"]


def test_non_spd_input_is_floored_and_counted():
    C = {c: np.array([1.0, 1.0, 1.0]) if c in DIAG else np.zeros(3) for c in ALL6}
    C["xy"] = np.array([0.0, 1.0, 0.0])          # eigenvalue 0 at point 1
    C["zz"] = np.array([1.0, 1.0, -1e-14])       # eigenvalue -1e-14 at point 2
    with np.errstate(**cf.ERRSTATE):
        y, counts = cf.forward(C, cf.plan(ALL6, OLDB))
    assert counts["floored_eigenvalues"] == 2
    assert all(np.isfinite(v).all() for v in y.values())


def test_negative_diagonal_is_floored_and_counted():
    C = {"xx": np.array([2.0, -1.0, 0.0]), "yy": np.ones(3)}
    with np.errstate(**cf.ERRSTATE):
        y, counts = cf.forward(C, cf.plan(("xx", "yy"), OLDB))
    assert counts["floored_diagonals"] == 2
    assert y["log_xx"][1] == pytest.approx(math.log(cf.DIAG_FLOOR))


def test_correlation_of_one_is_clipped_and_counted():
    C = {"xx": np.array([4.0, 4.0, 1.0]), "yy": np.array([1.0, 1.0, 1.0]),
         "xy": np.array([2.0, -2.5, 0.5])}
    with np.errstate(**cf.ERRSTATE):
        y, counts = cf.forward(C, cf.plan(("xx", "yy", "xy"), OLDB))
    assert counts["clipped_r_xy"] == 2
    assert np.isfinite(y["atanh_r_xy"]).all()
    assert abs(y["atanh_r_xy"][0]) == pytest.approx(math.atanh(cf.R_MAX))


def test_trace_at_or_above_L2_is_clipped_and_reconstructs_inside():
    model = Model("fene-p", 100.0, "L2")
    C = {"xx": np.array([60.0, 98.0, 1.0]), "yy": np.array([40.0, 1.0, 1.0]), "zz": np.array([5.0, 1.0, 1.0])}
    p = cf.plan(DIAG, model)
    with np.errstate(**cf.ERRSTATE):
        y, counts = cf.forward(C, p)
        Cr, trCr = cf.inverse(y, p)
    assert counts["clipped_trace"] == 2
    assert (trCr < model.L2).all() and (trCr > 0).all()


def test_extreme_composition_and_softmax_overflow():
    model = FENE
    C = {"xx": np.array([1e-6 * 3, 1.0]), "yy": np.array([1.0, 1.0]), "zz": np.array([2.0, 1.0])}
    p = cf.plan(DIAG, model)
    with np.errstate(**cf.ERRSTATE):
        y, _ = cf.forward(C, p)
        Cr, _ = cf.inverse(y, p)
        big = {"trace_u": np.array([0.0]), "alr_xx": np.array([800.0]), "alr_yy": np.array([-800.0])}
        Cb, _ = cf.inverse(big, p)
    np.testing.assert_allclose(Cr["xx"], C["xx"], rtol=1e-12)
    assert all(np.isfinite(v).all() for v in Cb.values())


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------


def _subsets():
    for k in range(1, 7):
        yield from itertools.combinations(ALL6, k)


def test_routing_covers_every_subset_with_decodable_order():
    for comps in _subsets():
        for model in (FENE, OLDB):
            for diag_mode, use_matrix_log in itertools.product(cf.DIAG_MODES, (True, False)):
                try:
                    p = cf.plan(comps, model, diag_mode, use_matrix_log)
                except ValueError:
                    continue
                assert set(p.paths) == set(comps)
                names = [f.name for f in p.fields]
                assert len(names) == len(set(names))
                decoded = set()
                for f in p.fields:
                    assert set(f.deps) <= decoded, (comps, f)
                    if f.transform == "matlog":
                        decoded |= set(ALL6)
                    elif f.transform == "trace_comp_v":
                        decoded |= set(DIAG)
                    elif f.transform in ("log", "atanh_corr", "asinh"):
                        decoded.add(f.name[-2:])
                assert decoded == set(comps)
                C = spd_sample(50, L2=model.L2)
                Cr, _ = cf.inverse(cf.forward({c: C[c] for c in comps}, p)[0], p)
                assert set(Cr) == set(comps)


@pytest.mark.parametrize("comps,model,diag_mode,expected", [
    (ALL6, FENE, "auto", "matlog(xx,yy,zz,xy,xz,yz) + trace field + trace correction"),
    (ALL6, OLDB, "auto", "matlog(xx,yy,zz,xy,xz,yz)"),
    (("xx",), FENE, "auto", "log(xx)"),
    (("xx", "yy", "xy"), FENE, "auto", "log(xx,yy) + atanh_corr(xy)"),
    (("xx", "xy"), FENE, "auto", "log(xx) + asinh(xy)"),
    (("xy", "yz"), FENE, "auto", "asinh(xy,yz)"),
    (("xx", "yy", "zz"), FENE, "auto", "trace_comp(xx,yy,zz)"),
    (("xx", "yy", "zz"), OLDB, "auto", "log(xx,yy,zz)"),
    (("xx", "yy", "zz"), OLDB, "trace-comp", "trace_comp(xx,yy,zz)"),
    (("xx", "yy", "zz"), FENE, "independent", "log(xx,yy,zz) + trace field"),
    (("xx", "yy", "zz", "xy"), FENE, "auto", "trace_comp(xx,yy,zz) + atanh_corr(xy)"),
    (("xx", "yy", "zz", "xy", "xz"), FENE, "auto", "trace_comp(xx,yy,zz) + atanh_corr(xy,xz)"),
    (("xx", "yy", "zz", "yz"), FENE, "auto", "trace_comp(xx,yy,zz) + atanh_corr(yz)"),
])
def test_routing_table(comps, model, diag_mode, expected):
    assert cf.plan(comps, model, diag_mode).describe() == expected


def test_no_matrix_log_falls_back_to_diag_path():
    p = cf.plan(ALL6, FENE, use_matrix_log=False)
    assert p.describe() == "trace_comp(xx,yy,zz) + atanh_corr(xy,xz,yz)"
    assert [f.name for f in p.fields] == ["trace_u", "alr_xx", "alr_yy", "atanh_r_xy", "atanh_r_xz", "atanh_r_yz"]


def test_trace_opt_outs():
    p = cf.plan(ALL6, FENE, trace_correction=False)
    assert p.trace_field and not p.trace_correction
    p = cf.plan(ALL6, FENE, trace_field=False)
    assert not p.trace_field and not p.trace_correction


@pytest.mark.parametrize("kwargs", [
    dict(components=("xx", "yy"), model=FENE, use_matrix_log=False),
    dict(components=ALL6, model=FENE, diag_mode="independent"),
    dict(components=("xx", "yy"), model=FENE, diag_mode="trace-comp"),
    dict(components=("xy",), model=OLDB, diag_mode="independent"),
    dict(components=("xx", "yy", "zz"), model=FENE, trace_field=False),
    dict(components=ALL6, model=OLDB, trace_field=False),
    dict(components=("xx", "yy", "zz"), model=FENE, diag_mode="independent", trace_correction=False),
    dict(components=ALL6, model=FENE, trace_field=False, trace_correction=True),
    dict(components=("ab",), model=OLDB),
    dict(components=(), model=OLDB),
])
def test_plan_rejects_settings_without_effect(kwargs):
    with pytest.raises(ValueError):
        cf.plan(**kwargs)
