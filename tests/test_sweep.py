import numpy as np
import pytest

from turbcompress.pipeline import roundtrip
from turbcompress.sweep import suggest_param_for_target_error, sweep_params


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


@pytest.mark.parametrize("mode, search_range, looser", [
    ("fixed_accuracy", (1e-6, 1e-1), 4.0),   # error grows with param
    ("fixed_rate", (1.0, 32.0), 0.8),         # error shrinks with param
])
def test_suggest_param_finds_loosest_in_both_directions(mode, search_range, looser):
    arr = _smooth()
    target = 1e-3

    def err(p):
        return np.abs(arr - roundtrip(arr, "zfp", mode, p)[1]).max()

    p = suggest_param_for_target_error(arr, "zfp", mode, target, search_range, max_iters=25)
    assert err(p) <= target
    # the answer is at the boundary: loosening it further breaks the target
    assert err(p * looser) > target
