import sys

import numpy as np
import pytest

from turbcompress.codecs import (
    CodecUnavailable,
    check_mode,
    codec_names,
    extension,
    get_codec,
)


def _rand_field(shape=(8, 8, 8)):
    return np.random.default_rng(42).random(shape).astype(np.float64)


def test_registry_lists_zfp():
    assert "zfp" in codec_names()
    assert extension("zfp") == ".zfp"
    assert get_codec("zfp").DEFAULT_MODE == "fixed_accuracy"


def test_unknown_codec_names_the_known_ones():
    with pytest.raises(ValueError, match="zfp"):
        get_codec("nope")


def test_missing_dependency_gives_install_hint(monkeypatch):
    monkeypatch.delitem(sys.modules, "turbcompress.codecs.zfp", raising=False)
    monkeypatch.setitem(sys.modules, "zfpy", None)  # makes `import zfpy` fail
    with pytest.raises(CodecUnavailable, match=r"pip install -e '\.\[zfp\]'"):
        get_codec("zfp")


def test_check_mode_rejects_mode_of_another_codec():
    check_mode("zfp", "fixed_rate")
    with pytest.raises(ValueError, match="fixed_accuracy"):
        check_mode("zfp", "abs")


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
