import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from nif_torch.surfaces import cases


class SurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clouds = {c.key: c for c in cases()}

    def test_repeatable_fresh_clouds(self):
        first = list(cases(257, seed=10))
        self.assertEqual([c.key for c in first], list(self.clouds))
        self.assertEqual([c.key for c in first[:2]], ["ellipsoid", "posed"])
        for a, b, other in zip(first, cases(257, 10), cases(257, 11), strict=True):
            with self.subTest(case=a.key):
                self.assertEqual(a.points.shape, (257, 3))
                self.assertEqual(a.truth.shape, (257, 3))
                self.assertTrue(np.isfinite(a.points).all())
                assert_allclose(np.linalg.norm(a.truth, axis=1), 1, rtol=1e-13)
                assert_array_equal(a.points, b.points)
                assert_array_equal(a.truth, b.truth)
                self.assertFalse(np.array_equal(a.points, other.points))
        with self.assertRaises(ValueError):
            list(cases(1))

    def test_ellipsoid_and_rigid_motion(self):
        clean, posed = self.clouds["ellipsoid"], self.clouds["posed"]
        axes = np.array([1.6, 1, 0.65])
        assert_allclose(np.linalg.norm(clean.points / axes, axis=1), 1)
        grad = clean.points / axes**2
        assert_allclose(clean.truth, grad / np.linalg.norm(grad, axis=1, keepdims=True))
        c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        assert_allclose(
            (posed.points - [1.25, -0.75, 0.5]) @ rotation, clean.points, atol=1e-14
        )
        assert_allclose(posed.truth @ rotation, clean.truth, atol=1e-14)

    def test_noise_uses_clean_targets(self):
        clean, noisy = self.clouds["ellipsoid"], self.clouds["noisy"]
        assert_array_equal(noisy.truth, clean.truth)
        noise = noisy.points - clean.points
        assert_allclose(noise.mean(axis=0), 0, atol=0.0006)
        assert_allclose(np.cov(noise.T), 0.01**2 * np.eye(3), atol=8e-6)

    def test_torus_tube(self):
        torus = self.clouds["torus"]
        center = torus.points.copy()
        center[:, 2] = 0
        radius = np.linalg.norm(center, axis=1, keepdims=True)
        self.assertLess(radius.min(), 0.7)
        self.assertGreater(radius.max(), 1.3)
        assert_allclose(torus.points - center / radius, 0.35 * torus.truth, atol=1e-14)

    def test_saddle_and_scan_lines(self):
        saddle, scan = self.clouds["saddle"], self.clouds["scanlines"]
        assert_array_equal(scan.points[:, 0], saddle.points[:, 0])
        rows = (scan.points[:, 1] + 1) * 8 - 0.5
        self.assertTrue(np.all(np.abs(rows - np.round(rows)) <= 0.02))
        assert_array_equal(np.bincount(np.round(rows).astype(int)), [256] * 16)
        for cloud in (saddle, scan):
            x, y, z = cloud.points.T
            nx, ny, nz = cloud.truth.T
            assert_allclose(z, 0.55 * (x**2 - y**2))
            self.assertTrue((nz > 0).all())
            assert_allclose(nx, -1.1 * x * nz)
            assert_allclose(ny, 1.1 * y * nz)

    def test_crease_faces(self):
        crease = self.clouds["crease"]
        x, _, z = crease.points.T
        assert_array_equal(np.unique(np.sign(x)), [-1, 1])
        assert_array_equal(np.abs(x), z)
        nx, ny, nz = crease.truth.T
        assert_allclose(nx, -np.sign(x) / np.sqrt(2))
        assert_allclose(ny, 0)
        assert_allclose(nz, 1 / np.sqrt(2))

    def test_sheet_gap_and_tangents(self):
        def height(x, y):
            return 0.16 * np.sin(np.pi * x) * np.cos(np.pi * y)

        x, y, z = self.clouds["sheets"].points.T
        nx, ny, nz = self.clouds["sheets"].truth.T
        assert_allclose(z - height(x, y), 0.03 * np.sign(nz))
        self.assertEqual((nz < 0).sum(), len(z) // 2)
        h = 1e-5
        dx = (height(x + h, y) - height(x - h, y)) / (2 * h)
        dy = (height(x, y + h) - height(x, y - h)) / (2 * h)
        assert_allclose(nx + nz * dx, 0, atol=1e-9)
        assert_allclose(ny + nz * dy, 0, atol=1e-9)
