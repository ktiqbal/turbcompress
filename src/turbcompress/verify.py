from __future__ import annotations

from typing import Optional

from .codecs import has_absolute_bound
from .io import read_raw_binary
from .metrics import basic_error_stats, spectrum_comparison_report
from .pipeline import roundtrip


def verify_roundtrip(
    raw_path: str,
    shape: tuple[int, ...],
    dtype: str,
    codec: str,
    mode: str,
    param: float,
    max_abs_error_threshold: Optional[float] = None,
    check_spectrum: bool = False,
    dx: Optional[tuple[float, float, float]] = None,
    order: str = "F",
) -> dict:
    """Round-trip a raw file in memory; passes if max_abs_error <= max_abs_error_threshold
    (default: the mode's absolute error bound)."""
    if max_abs_error_threshold is None and not has_absolute_bound(codec, mode):
        raise ValueError(f"{codec} {mode} has no absolute error bound; give a threshold")
    original = read_raw_binary(raw_path, shape, dtype, order)
    compressed, decompressed, resolved = roundtrip(original, codec, mode, param)
    if max_abs_error_threshold is None:
        max_abs_error_threshold = resolved.abs_bound

    stats = basic_error_stats(original, decompressed)
    passed = stats["max_abs_error"] <= max_abs_error_threshold

    result: dict = {
        "passed": passed,
        "max_abs_error_threshold": max_abs_error_threshold,
        "codec": codec,
        "mode": mode,
        "param": param,
        "field_std": resolved.field_std,
        "abs_bound": resolved.abs_bound,
        "compressed_bytes": len(compressed),
        "compression_ratio": original.nbytes / len(compressed),
        **stats,
    }

    if check_spectrum:
        if dx is None:
            raise ValueError("dx must be provided when check_spectrum=True")
        spec = spectrum_comparison_report(original, decompressed, dx)
        result["spectrum"] = spec

    return result
