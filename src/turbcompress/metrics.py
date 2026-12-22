from __future__ import annotations

import numpy as np

# Shell energies below this fraction of the total are FFT round-off (fp64 puts
# them ~1e-30 and below), not resolved content.
_SPECTRUM_ROUNDOFF_FLOOR = 1e-20


class RunningErrorStats:
    """basic_error_stats accumulated over pieces (e.g. slabs) of one field."""

    def __init__(self):
        self.n = 0
        self.sum_sq = 0.0
        self.sum_abs = 0.0
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.vmin = float("inf")
        self.vmax = float("-inf")

    def update(self, original: np.ndarray, decompressed: np.ndarray) -> "RunningErrorStats":
        diff = original.astype(np.float64) - decompressed.astype(np.float64)
        abs_diff = np.abs(diff)
        abs_orig = np.abs(original)
        # where original == 0 the relative error is taken as 0
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(abs_orig > 0, abs_diff / abs_orig, 0.0)
        if diff.size:
            self.n += diff.size
            self.sum_sq += float(np.sum(diff**2))
            self.sum_abs += float(abs_diff.sum())
            self.max_abs = max(self.max_abs, float(abs_diff.max()))
            self.max_rel = max(self.max_rel, float(rel.max()))
            self.vmin = min(self.vmin, float(original.min()))
            self.vmax = max(self.vmax, float(original.max()))
        return self

    def result(self) -> dict:
        value_range = self.vmax - self.vmin
        rms = float(np.sqrt(self.sum_sq / self.n))
        if rms == 0:
            psnr = float("inf")
        elif value_range == 0:
            psnr = float("nan")
        else:
            psnr = float(20 * np.log10(value_range / rms))
        return {
            "max_abs_error": self.max_abs,
            "rms_error": rms,
            "mean_abs_error": self.sum_abs / self.n,
            "max_rel_error": self.max_rel,
            "value_range": value_range,
            "max_abs_error_over_range": self.max_abs / value_range if value_range > 0 else float("nan"),
            "psnr_db": psnr,
        }


def basic_error_stats(original: np.ndarray, decompressed: np.ndarray) -> dict:
    return RunningErrorStats().update(original, decompressed).result()


def divergence(
    velocity: np.ndarray,
    dx: tuple[float, float, float],
) -> np.ndarray:
    """Central-difference divergence of a (3, nx, ny, nz) or (nx, ny, nz, 3) field."""
    if velocity.shape[0] == 3 and velocity.ndim == 4:
        u, v, w = velocity[0], velocity[1], velocity[2]
    elif velocity.shape[-1] == 3 and velocity.ndim == 4:
        u, v, w = velocity[..., 0], velocity[..., 1], velocity[..., 2]
    else:
        raise ValueError(
            "velocity must be shape (3, nx, ny, nz) or (nx, ny, nz, 3)"
        )

    du_dx = np.gradient(u, dx[0], axis=0)
    dv_dy = np.gradient(v, dx[1], axis=1)
    dw_dz = np.gradient(w, dx[2], axis=2)
    return du_dx + dv_dy + dw_dz


def vorticity(
    velocity: np.ndarray,
    dx: tuple[float, float, float],
) -> np.ndarray:
    """Return vorticity vector field, same layout as velocity input."""
    if velocity.shape[0] == 3 and velocity.ndim == 4:
        u, v, w = velocity[0], velocity[1], velocity[2]
        leading = True
    elif velocity.shape[-1] == 3 and velocity.ndim == 4:
        u, v, w = velocity[..., 0], velocity[..., 1], velocity[..., 2]
        leading = False
    else:
        raise ValueError(
            "velocity must be shape (3, nx, ny, nz) or (nx, ny, nz, 3)"
        )

    dw_dy = np.gradient(w, dx[1], axis=1)
    dv_dz = np.gradient(v, dx[2], axis=2)
    du_dz = np.gradient(u, dx[2], axis=2)
    dw_dx = np.gradient(w, dx[0], axis=0)
    dv_dx = np.gradient(v, dx[0], axis=0)
    du_dy = np.gradient(u, dx[1], axis=1)

    wx = dw_dy - dv_dz
    wy = du_dz - dw_dx
    wz = dv_dx - du_dy

    if leading:
        return np.stack([wx, wy, wz], axis=0)
    return np.stack([wx, wy, wz], axis=-1)


def energy_spectrum(velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (k_bins, E_k) -- the shell-averaged 3-D energy spectrum.

    velocity: (3, nx, ny, nz) or (nx, ny, nz, 3).
    Assumes isotropic, periodic domain.
    """
    if velocity.shape[0] == 3 and velocity.ndim == 4:
        u, v, w = velocity[0], velocity[1], velocity[2]
    elif velocity.shape[-1] == 3 and velocity.ndim == 4:
        u, v, w = velocity[..., 0], velocity[..., 1], velocity[..., 2]
    else:
        raise ValueError(
            "velocity must be shape (3, nx, ny, nz) or (nx, ny, nz, 3)"
        )

    nx, ny, nz = u.shape
    uh = np.fft.fftn(u)
    vh = np.fft.fftn(v)
    wh = np.fft.fftn(w)

    energy_density = 0.5 * (
        np.abs(uh) ** 2 + np.abs(vh) ** 2 + np.abs(wh) ** 2
    ) / (nx * ny * nz) ** 2

    kx = np.fft.fftfreq(nx, d=1.0 / nx)
    ky = np.fft.fftfreq(ny, d=1.0 / ny)
    kz = np.fft.fftfreq(nz, d=1.0 / nz)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K = np.sqrt(KX**2 + KY**2 + KZ**2)

    k_max = int(np.floor(min(nx, ny, nz) / 2))
    k_bins = np.arange(0, k_max + 1, dtype=float)
    E_k = np.zeros(len(k_bins))

    k_int = np.round(K).astype(int)
    for i, k in enumerate(k_bins):
        mask = k_int == int(k)
        E_k[i] = energy_density[mask].sum()

    return k_bins, E_k


def spectrum_comparison_report(
    original: np.ndarray,
    decompressed: np.ndarray,
    dx: tuple[float, float, float],
) -> dict:
    div_orig = divergence(original, dx)
    div_dec = divergence(decompressed, dx)
    vort_orig = vorticity(original, dx)
    vort_dec = vorticity(decompressed, dx)

    k, E_orig = energy_spectrum(original)
    _, E_dec = energy_spectrum(decompressed)

    # Shells holding only FFT round-off (the k=0 shell of a zero-mean field,
    # empty shells of a single-mode field) would make the relative error
    # explode, so they are left out of the comparison.
    resolved = E_orig > _SPECTRUM_ROUNDOFF_FLOOR * E_orig.sum()
    spec_rel_err = np.abs(E_dec[resolved] - E_orig[resolved]) / E_orig[resolved]

    return {
        "divergence_max_abs_error": float(np.abs(div_dec - div_orig).max()),
        "divergence_rms_error": float(np.sqrt(np.mean((div_dec - div_orig) ** 2))),
        "vorticity_max_abs_error": float(np.abs(vort_dec - vort_orig).max()),
        "vorticity_rms_error": float(
            np.sqrt(np.mean((vort_dec - vort_orig) ** 2))
        ),
        "spectrum_k": k.tolist(),
        "spectrum_E_original": E_orig.tolist(),
        "spectrum_E_decompressed": E_dec.tolist(),
        "spectrum_max_rel_error": float(spec_rel_err.max()),
        "spectrum_mean_rel_error": float(spec_rel_err.mean()),
    }
