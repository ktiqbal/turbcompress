"""
Tests use a Taylor-Green vortex snapshot as a divergence-free synthetic ground truth.
At t=0, the TG vortex is: u = sin(x)cos(y)cos(z), v = -cos(x)sin(y)cos(z), w = 0
which is analytically divergence-free (up to numerical differentiation error).
"""
import numpy as np
import pytest

from turbcompress.metrics import (
    RunningErrorStats,
    basic_error_stats,
    divergence,
    energy_spectrum,
    spectrum_comparison_report,
    vorticity,
)


def _taylor_green(n=16):
    """Return (velocity, dx) for a Taylor-Green vortex on [0, 2pi]^3."""
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)
    vel = np.stack([u, v, w], axis=0)  # (3, n, n, n)
    dx = (2 * np.pi / n,) * 3
    return vel, dx


def test_basic_error_stats_range_and_psnr():
    orig = np.array([0.0, 1.0, 2.0, 4.0])
    dec = orig + np.array([0.1, -0.1, 0.1, -0.1])
    s = basic_error_stats(orig, dec)
    assert s["value_range"] == 4.0
    assert s["max_abs_error"] == pytest.approx(0.1)
    assert s["max_abs_error_over_range"] == pytest.approx(0.025)
    assert s["rms_error"] == pytest.approx(0.1)
    assert s["psnr_db"] == pytest.approx(20 * np.log10(4.0 / 0.1))


def test_basic_error_stats_lossless_psnr_is_inf():
    orig = np.linspace(0, 1, 10)
    assert basic_error_stats(orig, orig.copy())["psnr_db"] == float("inf")


def test_basic_error_stats_identical():
    arr = np.ones((4, 4, 4))
    stats = basic_error_stats(arr, arr)
    assert stats["max_abs_error"] == 0.0
    assert stats["rms_error"] == 0.0
    assert stats["max_rel_error"] == 0.0


def test_basic_error_stats_known_error():
    orig = np.ones((10,))
    dec = orig + 0.1
    stats = basic_error_stats(orig, dec)
    assert abs(stats["max_abs_error"] - 0.1) < 1e-12
    assert abs(stats["mean_abs_error"] - 0.1) < 1e-12


def test_basic_error_stats_zero_original():
    orig = np.zeros((5,))
    dec = np.ones((5,)) * 1e-3
    stats = basic_error_stats(orig, dec)
    # rel error where original==0 should be 0 (not nan/inf)
    assert stats["max_rel_error"] == 0.0


def test_divergence_taylor_green_near_zero():
    vel, dx = _taylor_green(n=32)
    div = divergence(vel, dx)
    # np.gradient uses one-sided differences at domain edges (not periodic),
    # giving O(dx) error at boundaries. Interior is machine-precision zero.
    interior = div[1:-1, 1:-1, 1:-1]
    assert np.abs(interior).max() < 1e-10


def test_divergence_trailing_axis():
    vel, dx = _taylor_green(n=16)
    vel_t = np.moveaxis(vel, 0, -1)  # (n, n, n, 3)
    div_leading = divergence(vel, dx)
    div_trailing = divergence(vel_t, dx)
    np.testing.assert_allclose(div_leading, div_trailing, atol=1e-12)


def test_divergence_wrong_shape_raises():
    with pytest.raises(ValueError):
        divergence(np.ones((4, 4, 4)), (1.0, 1.0, 1.0))


def test_vorticity_shape_leading():
    vel, dx = _taylor_green(n=8)
    w = vorticity(vel, dx)
    assert w.shape == vel.shape


def test_vorticity_shape_trailing():
    vel, dx = _taylor_green(n=8)
    vel_t = np.moveaxis(vel, 0, -1)
    w = vorticity(vel_t, dx)
    assert w.shape == vel_t.shape


def test_energy_spectrum_positive():
    vel, _ = _taylor_green(n=16)
    k, E = energy_spectrum(vel)
    assert (E >= 0).all()
    assert len(k) == len(E)


def test_energy_spectrum_total_energy():
    """Shell-summed spectrum should approximate 0.5 * sum(u^2+v^2+w^2) / N^3."""
    vel, _ = _taylor_green(n=16)
    k, E = energy_spectrum(vel)
    n = 16
    expected = 0.5 * np.mean(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
    # spectrum sums to total energy (Parseval)
    np.testing.assert_allclose(E.sum(), expected, rtol=0.05)


def test_spectrum_comparison_report_keys():
    vel, dx = _taylor_green(n=8)
    report = spectrum_comparison_report(vel, vel, dx)
    for key in [
        "divergence_max_abs_error",
        "vorticity_max_abs_error",
        "spectrum_max_rel_error",
        "spectrum_k",
        "spectrum_E_original",
    ]:
        assert key in report


def test_spectrum_comparison_identical_zero_error():
    vel, dx = _taylor_green(n=8)
    report = spectrum_comparison_report(vel, vel, dx)
    assert report["divergence_max_abs_error"] == pytest.approx(0.0, abs=1e-15)
    assert report["vorticity_max_abs_error"] == pytest.approx(0.0, abs=1e-15)
    assert report["spectrum_max_rel_error"] == pytest.approx(0.0, abs=1e-15)


def test_spectrum_rel_error_ignores_roundoff_shells_after_compression():
    # Taylor-Green is zero-mean with energy in only a few shells; the rest
    # (including k=0) hold round-off, which must not dominate the relative error.
    from turbcompress.codecs import get_codec

    zfp = get_codec("zfp")
    vel, dx = _taylor_green(n=16)
    dec = zfp.decompress(zfp.compress(vel, "fixed_accuracy", 1e-6), vel.shape, "float64")
    report = spectrum_comparison_report(vel, dec, dx)
    assert report["spectrum_max_rel_error"] < 1e-3
    assert report["spectrum_mean_rel_error"] < 1e-3


def test_running_error_stats_over_slabs_matches_whole_field():
    rng = np.random.default_rng(0)
    orig = rng.standard_normal((6, 5, 8)) * 10
    dec = orig + rng.uniform(-0.1, 0.1, orig.shape)
    orig[2, 3, 4] = 0.0
    run = RunningErrorStats()
    for k in range(0, 8, 3):
        run.update(orig[..., k:k + 3], dec[..., k:k + 3])
    whole = basic_error_stats(orig, dec)
    got = run.result()
    assert set(got) == set(whole)
    for key in ("max_abs_error", "max_rel_error", "value_range", "max_abs_error_over_range"):
        assert got[key] == whole[key], key
    for key in ("rms_error", "mean_abs_error", "psnr_db"):
        assert got[key] == pytest.approx(whole[key], rel=1e-12), key
