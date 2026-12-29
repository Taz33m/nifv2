import unittest
from unittest.mock import patch

import numpy as np

from nif_torch.geometry import estimate, orient_toward, patch_stats


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)

    def assert_same_axes(self, actual, expected, atol=1e-12):
        np.testing.assert_allclose(
            np.linalg.norm(actual, axis=1), 1, atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(np.cross(actual, expected), 0, atol=atol)

    def test_oblique_plane(self):
        x, y = self.rng.uniform(-1, 1, (2, 90))
        points = np.column_stack((x, y, 3 * x - y + 6))
        ref = np.array([-3, 1, 1]) / np.sqrt(11)
        for method in ("pca", "quadric"):
            self.assert_same_axes(estimate(points, method=method), ref)

    def test_quadric_differentiates_at_query_including_mixed_term(self):
        # With the entire symmetric patch, the PCA frame has vertical normal.
        x, y = np.indices((5, 5)).reshape(2, -1) - 2
        points = np.column_stack((x, y, 0.2 * x**2 + 0.1 * x * y - 0.1 * y**2))
        ref = np.column_stack((-0.4 * x - 0.1 * y, -0.1 * x + 0.2 * y, np.ones_like(x)))
        self.assert_same_axes(estimate(points, k=len(points)), unit(ref))

    def test_sphere_accuracy(self):
        sphere = unit(self.rng.normal(size=(2048, 3)))
        for method, limit in (("pca", 1.5), ("quadric", 0.04)):
            normals = estimate(sphere, method=method)
            sine = np.linalg.norm(np.cross(normals, sphere), axis=1)
            self.assertLess(np.degrees(np.arcsin(sine)).mean(), limit)

    def test_stats_include_query_and_match_direct_calculation(self):
        points = self.rng.normal(size=(30, 3))
        k = 9
        with patch("nif_torch.geometry._BATCH_PAIRS", 4 * k):
            pca, jet, values, radii = patch_stats(points, k)
        self.assert_same_axes(pca, estimate(points, k, "pca"))
        self.assert_same_axes(jet, estimate(points, k))
        scale = np.linalg.norm(points - points.mean(axis=0), axis=1).max()
        for i, query in enumerate(points):
            d = np.linalg.norm(points - query, axis=1)
            ids = np.argsort(d)[:k]
            patch_cov = np.cov(points[ids].T, bias=True)
            w, v = np.linalg.eigh(patch_cov)
            np.testing.assert_allclose(values[i], w / scale**2, atol=1e-14)
            self.assertAlmostEqual(radii[i], d[ids[-1]] / scale)
            self.assertAlmostEqual(abs(pca[i] @ v[:, 0]), 1)

    def test_rigid_motion_scale_and_row_order(self):
        points = unit(self.rng.normal(size=(128, 3))) * [1.7, 1, 0.5]
        before = patch_stats(points)
        rotation, _ = np.linalg.qr(self.rng.normal(size=(3, 3)))
        order = self.rng.permutation(len(points))
        for scale in (1e-250, 1e250):
            moved = (points[order] @ rotation + [201, -13, 800]) * scale
            after = patch_stats(moved)
            for i in (0, 1):
                self.assert_same_axes(after[i], before[i][order] @ rotation, atol=1e-10)
            for i in (2, 3):
                np.testing.assert_allclose(after[i], before[i][order], atol=1e-12)

    def test_tied_boundary_is_stable_under_rotation(self):
        # The central query sees all 20 other points at the same distance.
        points = np.vstack([np.zeros(3), unit(self.rng.normal(size=(20, 3)))])
        rotation, _ = np.linalg.qr(self.rng.normal(size=(3, 3)))
        for method in ("pca", "quadric"):
            self.assert_same_axes(
                estimate(points @ rotation, 12, method),
                estimate(points, 12, method) @ rotation,
            )

    def test_insufficient_jet_rank_falls_back_to_plane(self):
        # With only two y values, the y^2 term duplicates the constant.
        x, y = np.indices((3, 2)).reshape(2, -1)
        points = np.column_stack((x - 1, y - 0.5, 0.1 * (x - 1) ** 2))
        for k in (4, 6):
            self.assert_same_axes(estimate(points, k), estimate(points, k, "pca"))

    def test_no_unique_plane(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            estimate(np.zeros((32, 3)))
        points = np.vstack((np.eye(3), np.full((3, 3), 50)))
        with patch("nif_torch.geometry._BATCH_PAIRS", 6):
            with self.assertRaisesRegex(ValueError, "row 3.*duplicate"):
                estimate(points, k=3)
        with self.assertRaisesRegex(ValueError, "collinear"):
            estimate(np.arange(96).reshape(32, 3))
        with self.assertRaisesRegex(ValueError, "isotropic"):
            estimate(np.vstack((np.eye(3), -np.eye(3))), k=6)

    def test_invalid_input(self):
        for points in (
            np.zeros((32, 6)),
            np.ones(32),
            np.eye(3, dtype=complex),
            np.eye(3, dtype=bool),
            np.full((3, 3), np.inf),
        ):
            with self.assertRaisesRegex(ValueError, "points"):
                estimate(points, k=3)
        for k in (0, 2, 4, 3.0, True, None):
            with self.assertRaisesRegex(ValueError, "k must"):
                estimate(np.eye(3), k)
        with self.assertRaisesRegex(ValueError, "method"):
            estimate(np.eye(3), 3, "other")

    def test_orientation_and_ties(self):
        points = np.eye(3)
        normals = np.array([[2, 0, 0], [0, -1, 0], [1, 0, 0]])
        original = normals.copy()
        facing = orient_toward(points, normals, [0, 0, 0])
        np.testing.assert_array_equal(normals, original)
        np.testing.assert_array_equal(facing, [[-2, 0, 0], [0, -1, 0], [1, 0, 0]])
        for eye in ([0, 0], [[0, 1, 2]], [0, 0, np.nan]):
            with self.assertRaisesRegex(ValueError, "viewpoint"):
                orient_toward(points, normals, eye)
        for invalid in (normals[:1], np.zeros_like(normals)):
            with self.assertRaisesRegex(ValueError, "normals"):
                orient_toward(points, invalid, [0, 0, 0])
