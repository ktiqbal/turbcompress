"""Channel-like velocity and pressure snapshots with different amplitudes per field.

u has a Reichardt mean profile at Re_tau = 180; u, v, w and p fluctuations are
random k^(-5/3) fields damped towards both walls and scaled to roughly channel-like
rms values in wall units, and p has a mean offset. The statistics are only
channel-like: the fields do not satisfy the Navier-Stokes equations or continuity.

Output: demo/data/channel/{u,v,w,p}_fld_XXXX.bin, float32, shape (128, 96, 128)
(x, wall-normal y, z), Fortran order.
"""
import os

import numpy as np

SHAPE = (128, 96, 128)
TIMESTEPS = [0, 100, 200]
RE_TAU = 180.0
RMS = {"u": 2.0, "v": 0.7, "w": 1.0, "p": 1.8}
DAMPING_LENGTH = {"u": 5.0, "v": 25.0, "w": 10.0, "p": 1.0}
P_MEAN = 50.0
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "channel")
RNG_SEED = 2024


def wall_distance(ny):
    """Distance to the nearest wall in wall units, on a tanh-stretched grid."""
    y = np.tanh(2.0 * np.linspace(-1, 1, ny)) / np.tanh(2.0)
    return RE_TAU * (1 - np.abs(y))


def reichardt(yp, kappa=0.41):
    return np.log(1 + kappa * yp) / kappa + 7.8 * (1 - np.exp(-yp / 11) - yp / 11 * np.exp(-yp / 3))


def fluctuation(rng, shape):
    """Zero-mean, unit-std field with a k^(-5/3) shell spectrum."""
    c = np.fft.rfftn(rng.standard_normal(shape))
    k = [np.fft.fftfreq(n, 1 / n) for n in shape[:2]] + [np.fft.rfftfreq(shape[2], 1 / shape[2])]
    k2 = sum(ki**2 for ki in np.meshgrid(*k, indexing="ij"))
    k2[0, 0, 0] = 1.0
    c *= k2 ** (-11 / 12)  # E(k) ~ k^2 |c|^2 ~ k^(-5/3)
    c[0, 0, 0] = 0.0
    field = np.fft.irfftn(c, shape)
    return field / field.std()


def channel_snapshot(rng, shape):
    yp = wall_distance(shape[1])[None, :, None]
    fields = {
        name: RMS[name] * (1 - np.exp(-yp / DAMPING_LENGTH[name])) * fluctuation(rng, shape)
        for name in RMS
    }
    fields["u"] += reichardt(yp)
    fields["p"] += P_MEAN
    return fields


def main():
    rng = np.random.default_rng(RNG_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    for t in TIMESTEPS:
        for name, field in channel_snapshot(rng, SHAPE).items():
            path = os.path.join(OUT_DIR, f"{name}_fld_{t:04d}.bin")
            field.astype(np.float32).ravel(order="F").tofile(path)
            print(f"  {os.path.basename(path)}  min={field.min():8.4f}  max={field.max():8.4f}  std={field.std():.4f}")
    print(f"channel-like fields {SHAPE} float32 written to {OUT_DIR}")


if __name__ == "__main__":
    main()
