"""Synthetic turbulence-like scalar snapshots with a k^(-5/3) spectrum.

A base field plus a small (5 %) independent perturbation per snapshot, so the
files resemble a solver's time series rather than copies of one field.

Output: demo/data/phi_fld_XXXX.bin, float64, shape (64, 64, 64), C order.
"""
import os

import numpy as np

N = 64
TIMESTEPS = [0, 100, 200, 300, 400, 500]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RNG_SEED = 2024


def turbulent_scalar_field(rng, n, alpha=5 / 3):
    """Random Fourier amplitudes scaled so |c_k|^2 ~ k^-alpha, transformed back
    and standardised to zero mean and unit std."""
    c = rng.standard_normal((n, n, n)) + 1j * rng.standard_normal((n, n, n))
    k = np.fft.fftfreq(n) * n
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)
    kmag[0, 0, 0] = 1.0
    c *= kmag ** (-alpha / 2)
    c[0, 0, 0] = 0.0
    field = np.real(np.fft.ifftn(c))
    return (field - field.mean()) / field.std()


def main():
    rng = np.random.default_rng(RNG_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    base = turbulent_scalar_field(rng, N)
    for t in TIMESTEPS:
        field = base + 0.05 * turbulent_scalar_field(rng, N)
        path = os.path.join(OUT_DIR, f"phi_fld_{t:04d}.bin")
        field.tofile(path)
        print(f"  {os.path.basename(path)}  min={field.min():8.4f}  max={field.max():8.4f}  std={field.std():.4f}")
    print(f"{len(TIMESTEPS)} fields ({N}^3 float64) written to {OUT_DIR}")


if __name__ == "__main__":
    main()
