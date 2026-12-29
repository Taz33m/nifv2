import unittest
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scan_check import evaluate, grid_proxy, parse_scan, scans


def plane():
    x, y = np.meshgrid(np.arange(5.0), np.arange(5.0))
    points = np.stack((x, y, np.zeros_like(x)), axis=2).reshape(-1, 3)
    return points, np.arange(25).reshape(5, 5)


class ScanTests(unittest.TestCase):
    def test_pin_before_parsing(self):
        path = Mock()
        path.read_bytes.return_value = b"wrong file"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            list(scans(path))

    def test_ascii_grid_uses_vertex_indices(self):
        data = b"""ply
format ascii 1.0
obj_info num_cols 3
obj_info num_rows 2
element vertex 3
property float x
property float y
property float z
element range_grid 6
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
1 2
0
1 1
1 0
0
0
"""
        points, grid = parse_scan(data)
        assert_array_equal(points, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        assert_array_equal(grid, [[2, -1, 1], [0, -1, -1]])
        for invalid in (
            data.replace(b"1 2", b"1 0"),
            data.replace(b"1 2", b"1 3"),
            data[:-2],
        ):
            with self.assertRaises(ValueError):
                parse_scan(invalid)

    def test_missing_neighbor_and_tilted_plane(self):
        points, grid = plane()
        points[:, 2] = 2 * points[:, 0] - 3 * points[:, 1]
        grid[2, 2] = -1
        grid[grid > 12] -= 1
        ids, normal, counts = grid_proxy(np.delete(points, 12, axis=0), grid)
        assert_array_equal(ids, [6, 8, 15, 17])
        assert_allclose(normal, np.tile([-2, 3, 1], (4, 1)) / np.sqrt(14))
        self.assertEqual(
            counts,
            {"points": 24, "missing": 20, "jump": 0, "degenerate": 0, "scored": 4},
        )

    def test_jump_and_degenerate_exclusions(self):
        points, grid = plane()
        points[12, 2] = 20
        ids, _, counts = grid_proxy(points, grid)
        assert_array_equal(ids, [6, 8, 16, 18])
        self.assertEqual(counts["jump"], 5)
        points, grid = plane()
        points[13] = points[11]
        ids, _, counts = grid_proxy(points, grid)
        self.assertNotIn(12, ids)
        self.assertEqual(counts["degenerate"], 1)

    def test_unsigned_angles_from_full_input(self):
        points, grid = plane()

        def compare(xyz):
            assert_array_equal(xyz, points)
            return {
                "pca": np.tile([0, 0, -1], (len(xyz), 1)),
                "quadric": np.tile([1, 0, 0], (len(xyz), 1)),
                "adaptive": np.tile([1, 0, -1], (len(xyz), 1)),
            }

        row = evaluate("plane", points, grid, compare)
        self.assertEqual(row["scored"], 9)
        self.assertEqual(row["pca_mean_deg"], 0)
        self.assertEqual(row["quadric_mean_deg"], 90)
        self.assertEqual(row["adaptive_p95_deg"], 45)
