"""Shared scoring and single-file, network-free visualization."""

import csv
import json
from pathlib import Path

import numpy as np

METHODS = {
    "xyz": "XYZ network",
    "pca": "PCA · 32",
    "quadric": "Quadratic · 32",
    "adaptive": "Adaptive fit",
}
TEMPLATE = Path(__file__).resolve().parent.parent / "viewer.html"


def unsigned_angles(normals, truth):
    """Angle between two axes, in degrees. Undefined axes must not score zero."""
    normals, truth = np.asarray(normals, float), np.asarray(truth, float)
    if normals.ndim != 2 or normals.shape[1] != 3 or normals.shape != truth.shape:
        raise ValueError("Expected two matching N x 3 matrices")
    for vectors in (normals, truth):
        if not np.isfinite(vectors).all() or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, rtol=1e-4
        ):
            raise ValueError("Expected finite unit normals for scoring")
    sine = np.linalg.norm(np.cross(normals, truth), axis=1)
    cosine = np.abs(np.sum(normals * truth, axis=1))
    return np.degrees(np.arctan2(sine, cosine))


def summary(errors):
    return dict(
        points=len(errors),
        mean_deg=errors.mean(),
        median_deg=np.median(errors),
        p95_deg=np.percentile(errors, 95),
        p99_deg=np.percentile(errors, 99),
        max_deg=errors.max(),
        within_5_deg_pct=100 * np.mean(errors <= 5),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v
                    for key, v in row.items()
                }
            )


def scene(key, title, description, points, truth, predictions, errors):
    # Limit viewer memory, never the actual export or the CSV scores.
    limit = 8192
    view = slice(None)
    if len(points) > limit:
        view = np.sort(
            np.random.default_rng(0).choice(len(points), limit, replace=False)
        )
        description = (
            f"Preview of {limit:,} of {len(points):,} points. Displayed statistics cover the preview. "
            + description
        )
    return dict(
        key=key,
        title=title,
        description=description,
        points=points[view].tolist(),
        rows=view.tolist() if isinstance(view, np.ndarray) else None,
        truth=None if truth is None else truth[view].round(7).tolist(),
        predictions={
            k: v[view].round(7).tolist() for k, v in predictions.items() if k in METHODS
        },
        errors=None
        if errors is None
        else {k: v[view].round(6).tolist() for k, v in errors.items() if k in METHODS},
    )


def write_viewer(path, scenes):
    methods = {k: METHODS[k] for k in METHODS if k in scenes[0]["predictions"]}
    data = json.dumps(
        {"methods": methods, "cases": scenes}, allow_nan=False, separators=(",", ":")
    )
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__NORMAL_DATA__") != 1:
        raise ValueError("Missing or repeated data placeholder in viewer template")
    path.write_text(
        template.replace("__NORMAL_DATA__", data.replace("<", r"\u003c")),
        encoding="utf-8",
    )
