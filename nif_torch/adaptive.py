"""Choose a tangent from local geometry alone. No global XYZ or reference labels."""

import json
from pathlib import Path

import numpy as np

from nif_torch.geometry import patch_stats

SCALES = (16, 32, 64, 128)
WEIGHTS = Path(__file__).with_name("selector.json")


def candidates(points):
    """Return 8 candidate axes and rotation/translation/scale invariant features."""
    axes, features, radii = [], [], []
    for k in SCALES:
        plane, jet, eigen, radius = patch_stats(points, k)
        axes.extend((plane, jet))
        # Relative thickness, anisotropy, and spread inside the patch.
        spread = np.sqrt(np.maximum(eigen, 0)) / radius[:, None]
        features.extend(spread.T)
        radii.append(radius)
    features.extend(r / radii[-1] for r in radii[:-1])
    axes = np.stack(axes, axis=1)
    # Sines of pairwise angles capture stability across scales and fits.
    # Cross products retain precision for nearly parallel estimates.
    i, j = np.triu_indices(axes.shape[1], k=1)
    disagreement = np.linalg.norm(np.cross(axes[:, i], axes[:, j]), axis=2)
    features = np.column_stack([*features, disagreement])
    return axes, np.log(np.maximum(features, 1e-6))


def _combine(axes, log_errors):
    # Favor candidates with lower predicted angular error. Average the
    # rank-one projectors so arbitrary sign flips have no influence.
    scores = np.exp(-3 * (log_errors - log_errors.min(axis=1, keepdims=True)))
    scatter = axes.swapaxes(1, 2) @ (axes * scores[:, :, None])
    values, vectors = np.linalg.eigh(scatter)
    result = vectors[:, :, -1].copy()
    tied = values[:, -1] - values[:, -2] < 1e-8 * values[:, -1]
    result[tied] = axes[tied, scores[tied].argmax(axis=1)]
    return result


def _predict(model, features):
    def array(values, shape):
        a = np.asarray(values, dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Expected a finite selector parameter of shape {shape}")
        return a

    width = (features.shape[1],)
    mean, std = array(model["mean"], width), array(model["std"], width)
    if (std <= 0).any() or len(model["layers"]) != 3:
        raise ValueError("Invalid selector normalization or layer count")
    x = (features - mean) / std
    for i, size in enumerate((32, 24, 2 * len(SCALES))):
        layer = model["layers"][i]
        w = array(layer["weight"], (size, x.shape[1]))
        x = x @ w.T + array(layer["bias"], (size,))
        if i < 2:
            x = np.maximum(x, 0)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite selector output")
    return x


def compare(points, weights=WEIGHTS, *, sweep=False):
    """Run the frozen selector and both k=32 baselines on the same points."""
    if len(points) < SCALES[-1]:
        raise ValueError(f"Adaptive normals require at least {SCALES[-1]} points")
    model = json.loads(Path(weights).read_text())
    if tuple(model["scales"]) != SCALES:
        raise ValueError("Selector weights do not match the patch scales")
    axes, features = candidates(points)
    x = _predict(model, features)
    # On small clouds the largest neighborhoods can wrap around an object.
    # Bound the support of blended candidates to 1/16 of the cloud. When
    # only one scale remains, use the most local quadratic fit directly.
    # All scales still supply context to the network on larger clouds.
    keep = 2 * sum(16 * k <= len(points) for k in SCALES)
    adaptive = axes[:, 1] if keep <= 2 else _combine(axes[:, :keep], x[:, :keep])
    result = {"pca": axes[:, 2], "quadric": axes[:, 3], "adaptive": adaptive}
    if sweep:
        if keep < len(SCALES) * 2:
            result["uncapped"] = _combine(axes, x)
        for i, k in enumerate(SCALES):
            if k != 32:
                result[f"pca{k}"] = axes[:, 2 * i]
                result[f"quadric{k}"] = axes[:, 2 * i + 1]
    return result
