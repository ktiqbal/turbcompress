import numpy as np
import pytest

from turbcompress.pipeline import roundtrip
from turbcompress.sweep import suggest_param_for_target_error, sweep_params

from .conftest import require


def _smooth(shape=(16, 16, 16)):
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    return np.sin(5 * x) * np.cos(3 * y) + z


def test_sweep_params_rows():
    arr = _smooth()
    rows = sweep_params(arr, "zfp", "fixed_accuracy", [1e-2, 1e-4])
    assert [r["param"] for r in rows] == [1e-2, 1e-4]
    assert all(r["codec"] == "zfp" and r["mode"] == "fixed_accuracy" for r in rows)
    assert rows[0]["compression_ratio"] > rows[1]["compression_ratio"]
    assert rows[1]["max_abs_error"] <= 1e-4


@pytest.mark.parametrize("codec, mode, search_range, looser", [
    ("zfp", "fixed_accuracy", (1e-6, 1e-1), 4.0),   # error grows with param
    ("zfp", "fixed_rate", (1.0, 32.0), 0.8),         # error shrinks with param
    ("sz3", "abs", (1e-6, 1e-1), 1.5),
    ("sz3", "psnr", (20.0, 140.0), 0.95),
    ("zfp", "std", (1e-6, 1e-1), 4.0),
    ("sz3", "std", (1e-6, 1e-1), 1.5),
])
def test_suggest_param_finds_loosest_in_both_directions(codec, mode, search_range, looser):
    require(codec)
    arr = _smooth()
    target = 1e-3

    def err(p):
        return np.abs(arr - roundtrip(arr, codec, mode, p)[1]).max()

    p = suggest_param_for_target_error(arr, codec, mode, target, search_range, max_iters=25)
    assert err(p) <= target
    # the answer is at the boundary: loosening it further breaks the target
    assert err(p * looser) > target


def test_sweep_records_std_and_bound():
    arr = _smooth()
    rows = sweep_params(arr, "zfp", "std", [1e-2, 1e-3])
    assert [r["abs_bound"] for r in rows] == pytest.approx([1e-2 * arr.std(), 1e-3 * arr.std()])
    assert all(r["max_abs_error"] <= r["abs_bound"] for r in rows)
