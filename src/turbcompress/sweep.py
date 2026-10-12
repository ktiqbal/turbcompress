from __future__ import annotations

import csv

import numpy as np

from .compress import compress_array, decompress_array
from .metadata import ZfpMode
from .metrics import basic_error_stats


def sweep_params(
    array: np.ndarray,
    mode: ZfpMode,
    param_values: list[float],
) -> list[dict]:
    original_bytes = array.nbytes
    results = []
    for param in param_values:
        compressed = compress_array(array, mode, param)
        decompressed = decompress_array(compressed, array.shape, str(array.dtype))
        stats = basic_error_stats(array, decompressed)
        comp_ratio = original_bytes / len(compressed)
        results.append(
            {
                "mode": mode,
                "param": param,
                "compressed_bytes": len(compressed),
                "compression_ratio": comp_ratio,
                **stats,
            }
        )
    return results


def sweep_to_csv(results: list[dict], out_path: str) -> None:
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def suggest_param_for_target_error(
    array: np.ndarray,
    mode: ZfpMode,
    target_max_abs_error: float,
    search_range: tuple[float, float],
    max_iters: int = 30,
    tol: float = 1e-10,
) -> float:
    """
    Binary search over param to find the largest value (loosest setting)
    that keeps max_abs_error <= target.

    For fixed_accuracy: larger param = looser tolerance = smaller file.
    For fixed_rate: larger param = more bits/value = smaller error.
    For fixed_precision: larger param = more mantissa bits = smaller error.
    """
    lo, hi = float(search_range[0]), float(search_range[1])

    def error_at(p: float) -> float:
        c = compress_array(array, mode, p)
        d = decompress_array(c, array.shape, str(array.dtype))
        return float(np.abs(array - d).max())

    if mode == "fixed_accuracy":
        # larger tolerance -> larger error; binary search for largest tolerance
        # whose error is still <= target
        for _ in range(max_iters):
            mid = (lo + hi) / 2.0
            if abs(hi - lo) < tol:
                break
            if error_at(mid) <= target_max_abs_error:
                lo = mid  # can afford looser (larger) tolerance
            else:
                hi = mid
        return lo
    else:
        # fixed_rate / fixed_precision: larger param -> smaller error
        # binary search for smallest param that achieves target
        for _ in range(max_iters):
            mid = (lo + hi) / 2.0
            if abs(hi - lo) < tol:
                break
            if error_at(mid) <= target_max_abs_error:
                hi = mid  # can use tighter (smaller) param
            else:
                lo = mid
        return hi
