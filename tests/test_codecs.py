import sys

import numpy as np
import pytest

from turbcompress.codecs import (
    CodecUnavailable,
    check_mode,
    codec_names,
    error_grows_with_param,
    extension,
    get_codec,
    has_absolute_bound,
)

from .conftest import require


def _rand_field(shape=(8, 8, 8)):
    return np.random.default_rng(42).random(shape).astype(np.float64)


def test_registry():
    assert codec_names() == ["zfp", "sz3"]
    assert (extension("zfp"), extension("sz3")) == (".zfp", ".sz3")
    assert get_codec("zfp").DEFAULT_MODE == "fixed_accuracy"
    assert get_codec("sz3").DEFAULT_MODE == "abs"


def test_unknown_codec_names_the_known_ones():
    with pytest.raises(ValueError, match="zfp"):
        get_codec("nope")


@pytest.mark.parametrize("name, lib", [("zfp", "zfpy"), ("sz3", "pysz")])
def test_missing_dependency_gives_install_hint(monkeypatch, name, lib):
    monkeypatch.delitem(sys.modules, f"turbcompress.codecs.{name}", raising=False)
    monkeypatch.setitem(sys.modules, lib, None)  # makes `import <lib>` fail
    with pytest.raises(CodecUnavailable, match=rf"pip install -e '\.\[{name}\]'"):
        get_codec(name)


@pytest.mark.parametrize("name, own, other", [
    ("zfp", "fixed_rate", "abs"),
    ("sz3", "psnr", "fixed_accuracy"),
])
def test_check_mode_rejects_mode_of_another_codec(name, own, other):
    check_mode(name, own)
    with pytest.raises(ValueError, match=", ".join(get_codec(name).MODES)):
        check_mode(name, other)


def test_std_mode_is_valid_for_every_codec_with_an_absolute_mode(codec, monkeypatch):
    check_mode(codec.name, "std")
    assert has_absolute_bound(codec.name, "std")
    assert error_grows_with_param(codec.name, "std")
    monkeypatch.setattr(get_codec(codec.name), "ABSOLUTE_BOUND_MODES", ())
    assert not has_absolute_bound(codec.name, "std")
    with pytest.raises(ValueError, match="no mode 'std'"):
        check_mode(codec.name, "std")


# ---------------------------------------------------------------------------
# zfp
# ---------------------------------------------------------------------------


@pytest.fixture
def zfp():
    return get_codec("zfp")


def test_zfp_fixed_accuracy_within_tolerance(zfp):
    arr = _rand_field()
    tol = 1e-4
    dec = zfp.decompress(zfp.compress(arr, "fixed_accuracy", tol), arr.shape, "float64")
    assert dec.shape == arr.shape
    assert np.abs(arr - dec).max() <= tol


@pytest.mark.parametrize("mode, param", [("fixed_rate", 4.0), ("fixed_precision", 20)])
def test_zfp_other_modes_roundtrip(zfp, mode, param):
    arr = _rand_field()
    dec = zfp.decompress(zfp.compress(arr, mode, param), arr.shape, "float64")
    assert dec.shape == arr.shape and dec.dtype == arr.dtype


def test_zfp_reversible_raises(zfp):
    with pytest.raises(NotImplementedError):
        zfp.compress(_rand_field(), "reversible", 0)


def test_zfp_unknown_mode_raises(zfp):
    with pytest.raises(ValueError):
        zfp.compress(_rand_field(), "abs", 1.0)


def test_zfp_error_direction(zfp):
    assert zfp.error_grows_with_param("fixed_accuracy")
    assert not zfp.error_grows_with_param("fixed_rate")
    assert not zfp.error_grows_with_param("fixed_precision")


def test_zfp_version_is_installed_zfpy(zfp):
    from importlib.metadata import version
    assert zfp.version() == version("zfpy")


# ---------------------------------------------------------------------------
# sz3
# ---------------------------------------------------------------------------


@pytest.fixture
def sz3():
    require("sz3")
    return get_codec("sz3")


def _smooth_field(shape=(16, 8, 12)):
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    return np.sin(6 * x) * np.cos(3 * y) + z


def _sz3_roundtrip(sz3, arr, mode, param):
    dec = sz3.decompress(sz3.compress(arr, mode, param), arr.shape, str(arr.dtype))
    assert dec.shape == arr.shape and dec.dtype == arr.dtype
    return dec.astype(np.float64) - arr


# each mode's own guarantee, checked on the error it is defined on
@pytest.mark.parametrize("mode, param, bound_ok", [
    ("abs", 1e-4, lambda e, a, p: np.abs(e).max() <= p),
    ("rel", 1e-3, lambda e, a, p: np.abs(e).max() <= p * (a.max() - a.min())),
    ("psnr", 60.0, lambda e, a, p: 20 * np.log10((a.max() - a.min()) / np.sqrt((e ** 2).mean())) >= p),
    ("l2norm", 0.1, lambda e, a, p: np.linalg.norm(e) <= p),
])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sz3_modes_meet_their_bound(sz3, mode, param, bound_ok, dtype):
    arr = _smooth_field().astype(dtype)
    err = _sz3_roundtrip(sz3, arr, mode, param)
    assert np.abs(err).max() > 0  # actually lossy, so the bound check means something
    assert bound_ok(err, arr.astype(np.float64), param)


def test_sz3_handles_f_ordered_and_strided_arrays(sz3):
    arr = _smooth_field()
    for view in (np.asfortranarray(arr), np.pad(arr, 1)[1:-1, 1:-1, 1:-1]):
        err = _sz3_roundtrip(sz3, view, "abs", 1e-5)
        assert np.abs(err).max() <= 1e-5


def test_sz3_decompress_checks_shape_from_stream(sz3):
    arr = _smooth_field()
    data = sz3.compress(arr, "abs", 1e-4)
    with pytest.raises(ValueError, match=r"\(16, 8, 12\)"):
        sz3.decompress(data, (8, 16, 12), "float64")


def test_sz3_unknown_mode_raises(sz3):
    with pytest.raises(ValueError, match="abs, rel, psnr, l2norm"):
        sz3.compress(_rand_field(), "fixed_accuracy", 1e-3)


def test_sz3_error_direction(sz3):
    arr = _smooth_field()
    for mode, (small, big) in {"abs": (1e-5, 1e-2), "rel": (1e-5, 1e-2),
                               "l2norm": (1e-3, 1.0), "psnr": (40.0, 100.0)}.items():
        e_small = np.abs(_sz3_roundtrip(sz3, arr, mode, small)).max()
        e_big = np.abs(_sz3_roundtrip(sz3, arr, mode, big)).max()
        assert (e_big > e_small) == sz3.error_grows_with_param(mode), mode


def test_sz3_version_is_installed_pysz(sz3):
    from importlib.metadata import version
    assert sz3.version() == version("pysz")


@pytest.mark.parametrize("name, bounded", [("zfp", {"fixed_accuracy"}), ("sz3", {"abs"})])
def test_has_absolute_bound(name, bounded):
    require(name)
    for mode in get_codec(name).MODES:
        assert has_absolute_bound(name, mode) == (mode in bounded)
