from __future__ import annotations

import numpy as np


def plot_slice_comparison(
    original: np.ndarray,
    decompressed: np.ndarray,
    axis: int,
    index: int,
    out_path: str,
) -> None:
    import matplotlib.pyplot as plt

    orig_slice = np.take(original, index, axis=axis)
    dec_slice = np.take(decompressed, index, axis=axis)
    diff_slice = orig_slice - dec_slice

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    vmin = min(orig_slice.min(), dec_slice.min())
    vmax = max(orig_slice.max(), dec_slice.max())

    im0 = axes[0].imshow(orig_slice, vmin=vmin, vmax=vmax, origin="lower")
    axes[0].set_title("Original")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(dec_slice, vmin=vmin, vmax=vmax, origin="lower")
    axes[1].set_title("Decompressed")
    plt.colorbar(im1, ax=axes[1])

    abs_max = np.abs(diff_slice).max()
    im2 = axes[2].imshow(
        diff_slice, vmin=-abs_max, vmax=abs_max, cmap="RdBu_r", origin="lower"
    )
    axes[2].set_title(f"Difference (max |err| = {abs_max:.3e})")
    plt.colorbar(im2, ax=axes[2])

    fig.suptitle(f"Axis {axis}, index {index}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
