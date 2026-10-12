"""Chaotic scalar field: a hard case for compressors, to set against gen_fields.py.

Every (y, z) column is its own logistic-map trajectory along x
(x_next = r * x * (1 - x), r = 3.99, chaotic regime) from an independent random
start, so there is no spectral structure along x and no redundancy along y or z.

Output: demo/data/chaotic_fld_0000.bin, float64, shape (64, 64, 64), C order.
"""
import os

import numpy as np

N = 64
R = 3.99
RNG_SEED = 2024
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def chaotic_field(rng, n, r=R):
    x = 0.01 + 0.98 * rng.random((n, n))  # stay clear of the fixed points 0 and 1
    field = np.empty((n, n, n))
    field[0] = x
    for i in range(1, n):
        x = r * x * (1 - x)
        field[i] = x
    return field


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    field = chaotic_field(np.random.default_rng(RNG_SEED), N)
    path = os.path.join(OUT_DIR, "chaotic_fld_0000.bin")
    field.tofile(path)
    print(f"  chaotic_fld_0000.bin  min={field.min():8.4f}  max={field.max():8.4f}  std={field.std():.4f}")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
