"""Compare unoriented normals with grid differences on Stanford Bunny range scans.

Run with a local copy of https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz.
The grid proxy uses the same measurements as the estimators. Scores measure
agreement with a different stencil. Ground-truth normals are unknown.
"""

import argparse
import csv
import hashlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np

SHA256 = "a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84"


def parse_scan(data):
    """Read the pinned archive's ASCII XYZ + single-return range_grid layout."""
    header, _, body = data.partition(b"end_header\n")
    lines = header.decode("ascii").splitlines()
    if lines[:2] != ["ply", "format ascii 1.0"]:
        raise ValueError("Expected an ASCII PLY scan")
    fields = {
        line.rsplit(" ", 1)[0]: int(line.split()[-1])
        for line in lines
        if line.startswith(("obj_info num_", "element "))
    }
    rows, cols = fields["obj_info num_rows"], fields["obj_info num_cols"]
    n = fields["element vertex"]
    data = body.splitlines()
    if len(data) != n + rows * cols or fields["element range_grid"] != rows * cols:
        raise ValueError("Inconsistent range grid dimensions")
    points = np.loadtxt(data[:n], ndmin=2)
    if points.shape != (n, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite XYZ vertices")
    grid = np.full(rows * cols, -1, dtype=np.intp)
    for i, line in enumerate(data[n:]):
        if line.strip() == b"0":
            continue
        count, index = line.split()
        if count != b"1" or not 0 <= int(index) < n:
            raise ValueError("Expected one valid vertex per occupied cell")
        grid[i] = int(index)
    if not np.array_equal(np.sort(grid[grid >= 0]), np.arange(n)):
        raise ValueError("Each vertex must occur once in the grid")
    return points, grid.reshape(rows, cols)


def scans(path):
    """Verify the same bytes we read. Never extract files or load the mesh."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("SHA-256 mismatch for Stanford bunny.tar.gz")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive:
            name = Path(member.name)
            if member.isfile() and name.match("bunny/data/*.ply"):
                yield name.stem, *parse_scan(archive.extractfile(member).read())


def _edge_limit(points, grid):
    """Three median adjacent 3D edge lengths along the columns of this grid."""
    a, b = grid[:, :-1], grid[:, 1:]
    ok = (a >= 0) & (b >= 0)
    return 3 * np.median(np.linalg.norm(points[a[ok]] - points[b[ok]], axis=1))


def grid_proxy(points, grid):
    """Return retained vertex IDs, unit proxy normals and disjoint exclusions.

    Remove border or incomplete crosses, then jumps (separate limits for
    horizontal and vertical sampling), then zero or near-parallel tangents.
    """
    cross = np.stack(
        (
            grid[1:-1, 1:-1],
            grid[1:-1, :-2],
            grid[1:-1, 2:],
            grid[:-2, 1:-1],
            grid[2:, 1:-1],
        ),
        axis=-1,
    )
    full = cross[(cross >= 0).all(axis=-1)]
    if not len(full):
        raise ValueError("No complete grid crosses")
    center, left, right, up, down = full.T
    h, v = _edge_limit(points, grid), _edge_limit(points, grid.T)
    lengths = np.linalg.norm(points[full[:, 1:]] - points[center, None], axis=2)
    jump = (lengths > [h, h, v, v]).any(axis=1)

    dx = points[right] - points[left]
    dy = points[down] - points[up]
    normal = np.cross(dx, dy)
    area = np.linalg.norm(normal, axis=1)
    scale = np.linalg.norm(dx, axis=1) * np.linalg.norm(dy, axis=1)
    degenerate = (scale == 0) | (area < 0.1 * scale)
    good = ~(jump | degenerate)
    if not good.any():
        raise ValueError("No usable grid normals")
    counts = {
        "points": len(points),
        "missing": len(points) - len(full),
        "jump": int(jump.sum()),
        "degenerate": int((degenerate & ~jump).sum()),
        "scored": int(good.sum()),
    }
    return center[good], normal[good] / area[good, None], counts


def evaluate(name, points, grid, compare):
    indices, proxy, counts = grid_proxy(points, grid)
    row = {"scan": name, **counts}
    # The grid never enters an estimator. Every method sees all original XYZs.
    estimates = compare(points)
    for method in ("pca", "quadric", "adaptive"):
        pred = estimates[method][indices]
        if not np.isfinite(pred).all() or (np.linalg.norm(pred, axis=1) == 0).any():
            raise ValueError(f"Undefined {method} normals for {name}")
        sine = np.linalg.norm(np.cross(pred, proxy), axis=1)
        cosine = np.abs((pred * proxy).sum(axis=1))
        angles = np.degrees(np.arctan2(sine, cosine))
        row[f"{method}_mean_deg"] = round(float(angles.mean()), 6)
        row[f"{method}_p95_deg"] = round(float(np.percentile(angles, 95)), 6)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local bunny.tar.gz")
    args = parser.parse_args()
    from nif_torch.adaptive import compare

    writer = None
    try:
        for name, points, grid in scans(args.archive):
            row = evaluate(name, points, grid, compare)
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
