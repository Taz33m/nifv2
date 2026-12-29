"""Unsigned surface normals from local neighborhoods of a single XYZ cloud."""

import numpy as np
from scipy.spatial import cKDTree


# Bound the number of (query, neighbor) pairs in temporary arrays, including
# the k-by-6 quadratic designs and their SVDs. A single patch always fits.
_BATCH_PAIRS = 65_536


def _xyz(values, name):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 3 or values.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real N x 3 array")
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def _neighbors(tree, queries, k):
    # Look one point beyond the cutoff. On regular grids the arbitrary order
    # of equal-distance neighbors can otherwise change under a rigid motion.
    distances, indices = tree.query(queries, k=min(k + 1, tree.n))
    radii = distances[:, k - 1]
    if k < tree.n:
        tol = 1e-12
        tied = (radii > 0) & (distances[:, k] <= radii * (1 + tol))
        for i in np.flatnonzero(tied):
            ids = np.asarray(
                tree.query_ball_point(
                    queries[i], radii[i] * (1 + tol), return_sorted=True
                )
            )
            d = np.linalg.norm(tree.data[ids] - queries[i], axis=1)
            inside = d < radii[i] * (1 - tol)
            # Keep all closer points, then fill the boundary by input index.
            indices[i, :k] = np.concatenate((ids[inside], ids[~inside]))[:k]
    return indices[:, :k], radii


def _jet(offsets, frame):
    """Fit z(x,y) in the PCA frame, differentiating at the query (0,0)."""
    local = offsets @ frame
    z, x, y = local.transpose(2, 0, 1)
    # sqrt(2) makes the quadratic basis orthonormal in the space of
    # symmetric matrices, so conditioning is independent of tangent axes.
    design = np.stack((np.ones_like(x), x, y, x * x, np.sqrt(2) * x * y, y * y), axis=2)
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    # Fall back to zero slope (the PCA plane) for poorly constrained jets.
    good = s[:, -1] > np.sqrt(np.finfo(float).eps) * s[:, 0]
    rhs = np.einsum("bki,bk->bi", u, z)
    rhs = np.divide(rhs, s, out=np.zeros_like(rhs), where=good[:, None])
    slopes = np.einsum("bij,bi->bj", vt[:, :, 1:3], rhs)
    normal = frame[:, :, 0] - np.einsum("bij,bj->bi", frame[:, :, 1:], slopes)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


def estimate(points, k=32, method="quadric"):
    """Return unsigned unit normals in input order for a finite N x 3 cloud.

    Each patch contains the query and its k - 1 nearest neighbors. The PCA
    estimate is perpendicular to the least-squares plane. The quadric method
    fits a quadratic height field over that plane, falling back to PCA if
    k < 6 or the fit is ill-conditioned. Both require a unique local plane.
    Signs are arbitrary. Use orient_toward for a known scanner position.
    """
    if not isinstance(method, str) or method not in ("pca", "quadric"):
        raise ValueError("method must be 'pca' or 'quadric'")
    return _fit(points, k, method)


def patch_stats(points, k=32):
    """Return (PCA normals, quadric normals, covariance eigenvalues, radii).

    The first three arrays are N x 3. Eigenvalues are in ascending order for
    each patch, with population normalization (divisor k). The N radii are
    distances to the furthest patch member. Distances are in units of the
    cloud radius (greatest distance from the centroid), and eigenvalues are
    in squared units. These statistics are invariant to uniform scaling.
    """
    return _fit(points, k, "stats")


def _fit(points, k, method):
    points = _xyz(points, "points")
    n = len(points)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 3 <= k <= n:
        raise ValueError(f"k must be an integer between 3 and the point count ({n})")
    k = int(k)

    # Keep squared distances in range even for very small or large units.
    center = 0.5 * points.min(axis=0) + 0.5 * points.max(axis=0)
    cloud = points - center
    scale = np.max(np.abs(cloud))
    if scale == 0:
        raise ValueError("All points are duplicates")
    cloud /= scale
    tree = cKDTree(cloud)
    result = np.empty_like(cloud)
    if method == "stats":
        cloud_radius = np.linalg.norm(cloud - cloud.mean(axis=0), axis=1).max()
        pca = np.empty_like(cloud)
        eigenvalues = np.empty_like(cloud)
        patch_radii = np.empty(n)
    batch = max(1, _BATCH_PAIRS // k)
    for start in range(0, n, batch):
        rows = slice(start, start + batch)
        queries = cloud[rows]
        indices, radii = _neighbors(tree, queries, k)
        offsets = cloud[indices] - queries[:, None, :]
        # Zero radii yield a zero covariance and are diagnosed below.
        offsets /= np.where(radii > 0, radii, 1)[:, None, None]
        centered = offsets - offsets.mean(axis=1, keepdims=True)
        values, frame = np.linalg.eigh(centered.swapaxes(1, 2) @ centered)
        # The smallest eigenvector defines a plane only if it is unique.
        bad = values[:, 1] - values[:, 0] <= 64 * np.finfo(float).eps * values[:, 2]
        if bad.any():
            row = start + np.flatnonzero(bad)[0]
            raise ValueError(
                f"No unique plane at row {row} for k={k}. Check for duplicate, "
                "collinear or isotropic neighborhoods, or increase k."
            )
        plane = frame[:, :, 0]
        if method == "stats":
            pca[rows] = plane
            patch_radii[rows] = radii / cloud_radius
            # Undo the per-patch scaling before reporting the covariance.
            eigenvalues[rows] = np.maximum(values, 0) * patch_radii[rows, None] ** 2 / k
        if method == "pca" or k < 6:
            result[rows] = plane
        else:
            result[rows] = _jet(offsets, frame)
    if method == "stats":
        return pca, result, eigenvalues, patch_radii
    return result


def orient_toward(points, normals, viewpoint):
    """Flip normals to face a single scanner position, preserving ties and lengths."""
    points = _xyz(points, "points")
    normals = _xyz(normals, "normals")
    if normals.shape != points.shape:
        raise ValueError("points and normals must have the same shape")
    viewpoint = np.asarray(viewpoint)
    if viewpoint.shape != (3,):
        raise ValueError("viewpoint must be a 3-vector")
    eye = _xyz(viewpoint[None, :], "viewpoint")[0]
    lengths = np.max(np.abs(normals), axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("normals must be nonzero")
    # Scale before subtracting if opposite extremes could overflow.
    extent = max(np.max(np.abs(points), initial=0), np.max(np.abs(eye)))
    if extent > np.finfo(float).max / 8:
        eye, points = eye / 8, points / 8
    dots = np.sum((normals / lengths) * (eye - points), axis=1, keepdims=True)
    return np.where(dots < 0, -normals, normals)
