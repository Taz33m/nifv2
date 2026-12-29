"""Synthetic point clouds with known outward normals."""

import argparse
from pathlib import Path

import numpy as np


def generate_sphere_data(n_samples=10000, seed=42, axes=(1, 1, 1), noise=0.1):
    axes = np.asarray(axes, dtype=float)
    if axes.shape != (3,) or not np.all(np.isfinite(axes) & (axes > 0)):
        raise ValueError("Supply three positive, finite semi-axis lengths")
    if n_samples < 1 or not np.isfinite(noise) or not 0 <= noise < 1:
        raise ValueError("Use a positive sample count and noise in [0, 1)")
    rng = np.random.default_rng(seed)
    # Uniform directions on S² avoid oversampling either pole.
    directions = rng.normal(size=(n_samples, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = rng.uniform(1 - noise, 1 + noise, size=(n_samples, 1))
    points = directions * axes * radii
    # Gradient of sum((x_i / axis_i)^2) at the corresponding surface point.
    normals = directions / axes
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return np.column_stack((points, normals)).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--axes", type=float, nargs=3, default=(1, 1, 1))
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/sphere.npy"))
    args = parser.parse_args()
    data = generate_sphere_data(args.samples, args.seed, args.axes, args.noise)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, data)
    print(f"Wrote {len(data):,} point-normal pairs to {args.output}")
