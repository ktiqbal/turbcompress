from __future__ import annotations

from typing import Optional

from .compress import compress_array, decompress_array
from .io import read_raw_binary
from .metrics import basic_error_stats, spectrum_comparison_report


def verify_roundtrip(
    raw_path: str,
    shape: tuple[int, ...],
    dtype: str,
    mode: str,
    param: float,
    max_abs_error_threshold: float,
    check_spectrum: bool = False,
    dx: Optional[tuple[float, float, float]] = None,
    order: str = "C",
) -> dict:
    original = read_raw_binary(raw_path, shape, dtype, order)
    compressed = compress_array(original, mode, param)  # type: ignore[arg-type]
    decompressed = decompress_array(compressed, shape, dtype)

    stats = basic_error_stats(original, decompressed)
    passed = stats["max_abs_error"] <= max_abs_error_threshold

    result: dict = {
        "passed": passed,
        "max_abs_error_threshold": max_abs_error_threshold,
        "mode": mode,
        "param": param,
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
