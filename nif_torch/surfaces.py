"""Independent analytic point clouds for evaluating surface normal estimators."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np


class Case(NamedTuple):
    key: str
    title: str
    description: str
    points: np.ndarray
    truth: np.ndarray


# Right-handed rotation about y. Samples are rows, so multiply by its transpose.
_s = np.sqrt(3) / 2
POSE_ROTATION = np.array([[0.5, 0, _s], [0, 1, 0], [-_s, 0, 0.5]])
POSE_OFFSET = np.array([1.25, -0.75, 0.5])


def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _graph(x, y, z, dx, dy):
    """Points on z = f(x, y) and upward normals from its partial derivatives."""
    points = np.column_stack((x, y, z))
    truth = _unit(np.column_stack((-dx, -dy, np.ones_like(x))))
    return points, truth


def _saddle(x, y):
    return _graph(x, y, 0.55 * (x**2 - y**2), 1.1 * x, -1.1 * y)


def cases(n: int = 4096, seed: int = 2027) -> Iterator[Case]:
    """Yield fresh N×3 clouds with exact unit normals in corresponding row order.

    Closed surfaces face outward. Open graphs face up except for the lower
    sheet, which faces down. Noise affects only the measured coordinates.
    """
    if n < 2:
        raise ValueError("Use at least two points to sample both sheets")
    rng = np.random.default_rng(seed)

    axes = np.array([1.6, 1, 0.65])
    clean = _unit(rng.normal(size=(n, 3))) * axes
    normals = _unit(clean / axes**2)
    yield Case(
        "ellipsoid",
        "Clean ellipsoid",
        "Uniform sphere directions stretched along semi-axes 1.6, 1 and 0.65.",
        clean.copy(),
        normals.copy(),
    )
    yield Case(
        "posed",
        "Moved ellipsoid",
        "The same points rotated 60° about y, then shifted by (1.25, −0.75, 0.5).",
        clean @ POSE_ROTATION.T + POSE_OFFSET,
        normals @ POSE_ROTATION.T,
    )

    u, v = rng.uniform(-np.pi, np.pi, (2, n))
    ring = np.column_stack((np.cos(u), np.sin(u), np.zeros(n)))
    radial = ring * np.cos(v)[:, None]
    radial[:, 2] = np.sin(v)
    yield Case(
        "torus",
        "Torus",
        "A ring of radius 1 with a 0.35-radius tube. Inner normals face the hole.",
        ring + 0.35 * radial,
        radial,
    )

    x, y = rng.uniform(-1, 1, (2, n))
    yield Case(
        "saddle",
        "Saddle",
        "Uniform xy samples on a saddle that curves in opposite directions.",
        *_saddle(x, y),
    )
    lines = max(2, round(np.sqrt(n) / 4))
    rows = rng.permutation(np.arange(n) % lines)
    # Jitter belongs to the sample locations, so normals use the actual y.
    y = (rows + 0.5 + rng.uniform(-0.02, 0.02, n)) * (2 / lines) - 1
    yield Case(
        "scanlines",
        "Scan lines",
        f"The same saddle sampled along {lines} rows with jitter up to 2% of the spacing.",
        *_saddle(x, y),
    )

    # 1 - U is strictly positive. Neither face includes the ambiguous seam.
    side = rng.choice([-1, 1], size=n)
    x = side * (1 - rng.random(n))
    yield Case(
        "crease",
        "Sharp crease",
        "Two flat faces meet at 90°. Each sample lies strictly on one face.",
        *_graph(x, rng.uniform(-1, 1, n), np.abs(x), side, np.zeros(n)),
    )
    yield Case(
        "noisy",
        "Noisy ellipsoid",
        "Independent Gaussian noise per coordinate (σ = 0.01, 1% of the middle "
        "semi-axis). Normals refer to the clean points.",
        clean + rng.normal(scale=0.01, size=clean.shape),
        normals,
    )

    x, y = rng.uniform(-1, 1, (2, n))
    side = 2 * (rng.permutation(n) % 2) - 1
    u, v = np.pi * x, np.pi * y
    points, up = _graph(
        x,
        y,
        0.16 * np.sin(u) * np.cos(v) + 0.03 * side,
        0.16 * np.pi * np.cos(u) * np.cos(v),
        -0.16 * np.pi * np.sin(u) * np.sin(v),
    )
    yield Case(
        "sheets",
        "Thin sheets",
        "Two rippled surfaces with a vertical gap of 0.06 and opposite outward normals.",
        points,
        up * side[:, None],
    )
