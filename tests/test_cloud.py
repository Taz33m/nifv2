import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import benchmark
from cloud import export, load_cloud
from nif_torch.report import scene, unsigned_angles
from nif_torch.surfaces import cases


def data(path):
    html = (path / "index.html").read_text(encoding="utf-8")
    return json.loads(html.split('id="normal-data">', 1)[1].split("</script>", 1)[0])


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = next(cases(135))

    def test_unsigned_scoring_and_invalid(self):
        a = np.eye(3)
        np.testing.assert_allclose(unsigned_angles(a, -a), 0)
        np.testing.assert_allclose(unsigned_angles(a, a[::-1]), [90, 0, 90])
        for invalid in (np.zeros_like(a), np.full_like(a, np.nan), a[1:], 2 * a):
            with self.assertRaises(ValueError):
                unsigned_angles(a, invalid)

    def test_csv_and_unlabelled_cli(self):
        path = self.root / "sample.csv"
        np.savetxt(path, self.case.points, delimiter=",")
        output = self.root / "report"
        subprocess.run(
            [
                sys.executable,
                "cloud.py",
                path,
                "--output",
                output,
                "--viewpoint",
                "0",
                "0",
                "5",
            ],
            check=True,
        )
        xyz = np.loadtxt(output / "normals.xyz")
        np.testing.assert_array_equal(xyz[:, :3], self.case.points)
        np.testing.assert_array_equal(xyz[:, 3:], np.load(output / "normals.npy"))
        self.assertTrue(
            ((xyz[:, 3:] * ([0, 0, 5] - xyz[:, :3])).sum(axis=1) >= 0).all()
        )
        item = data(output)["cases"][0]
        self.assertIsNone(item["truth"])
        self.assertIsNone(item["errors"])
        self.assertFalse((output / "scores.csv").exists())
        with self.assertRaises(FileExistsError):
            export(self.case.points, self.case.truth, output)

    def test_labels_never_affect_fit_or_execute_html(self):
        path = self.root / "labelled.npy"
        np.save(path, np.column_stack((self.case.points, self.case.truth)))
        points, truth = load_cloud(path)
        title = "</script><script>alert(1)</script>"
        a, b = self.root / "a", self.root / "b"
        export(points, truth, a, title=title)
        export(points, np.roll(truth, 5, axis=0), b)
        np.testing.assert_array_equal(
            np.load(a / "normals.npy"), np.load(b / "normals.npy")
        )
        self.assertEqual(data(a)["cases"][0]["title"], title)
        self.assertNotEqual(
            (a / "scores.csv").read_bytes(), (b / "scores.csv").read_bytes()
        )

    def test_preview_row_mapping(self):
        points = np.arange(9000 * 3).reshape(-1, 3)
        view = scene("x", "x", "", points, None, {"pca": points}, None)
        self.assertEqual(len(view["points"]), 8192)
        np.testing.assert_array_equal(points[view["rows"]], view["points"])

    def test_benchmark_replay(self):
        rows, drift = benchmark(self.root, n=256, seeds=[41])
        self.assertEqual(len(rows), 8 * 10)
        self.assertLess(max(r["max_deg"] for r in drift), 1e-7)
        items = data(self.root)["cases"]
        with (self.root / "benchmark.csv").open() as f:
            saved = list(csv.DictReader(f))
        for item in items:
            for method, predicted in item["predictions"].items():
                dots = np.sum(np.array(predicted) * item["truth"], axis=1)
                # Independently recover angles, allowing for 7-decimal display vectors.
                angles = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
                np.testing.assert_allclose(angles, item["errors"][method], atol=0.04)
                row = next(
                    r
                    for r in saved
                    if r["case"] == item["key"] and r["method"] == method
                )
                self.assertAlmostEqual(
                    float(row["mean_deg"]), np.mean(item["errors"][method]), places=5
                )
