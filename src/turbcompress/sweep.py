from __future__ import annotations

import csv

import numpy as np

from .codecs import error_grows_with_param
from .metrics import basic_error_stats
from .pipeline import roundtrip


def sweep_params(
    array: np.ndarray,
    codec: str,
    mode: str,
    param_values: list[float],
) -> list[dict]:
    original_bytes = array.nbytes
    results = []
    for param in param_values:
        compressed, decompressed, resolved = roundtrip(array, codec, mode, param)
        stats = basic_error_stats(array, decompressed)
        comp_ratio = original_bytes / len(compressed)
        results.append(
            {
                "codec": codec,
                "mode": mode,
                "param": param,
                "field_std": resolved.field_std,
                "abs_bound": resolved.abs_bound,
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
    codec: str,
    mode: str,
    target_max_abs_error: float,
    search_range: tuple[float, float],
    max_iters: int = 30,
    tol: float = 1e-10,
) -> float:
    """Binary search for the loosest param in search_range whose max_abs_error
    is <= target. Whether looser means larger or smaller param comes from the
    codec (e.g. zfp tolerance vs bits per value)."""
    lo, hi = float(search_range[0]), float(search_range[1])

    def error_at(p: float) -> float:
        _, d, _ = roundtrip(array, codec, mode, p)
        return float(np.abs(array - d).max())

    if error_grows_with_param(codec, mode):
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
        for _ in range(max_iters):
            mid = (lo + hi) / 2.0
            if abs(hi - lo) < tol:
                break
            if error_at(mid) <= target_max_abs_error:
                hi = mid  # can use tighter (smaller) param
            else:
                lo = mid
        return hi
