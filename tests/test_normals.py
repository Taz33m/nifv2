import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from generate_data import generate_sphere_data
from nif_torch.data.dataset import NIFDataModule, PointwiseDataset
from nif_torch.models.nif import NIFModule
from predict import predict
from train import angles, train_nif
from visualize_results import plot_results


class NormalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "input.npy"

    def test_seed_and_sphere(self):
        data = generate_sphere_data()
        np.testing.assert_array_equal(data, generate_sphere_data())
        normals = data[:, 3:]
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose((normals**2).mean(axis=0), 1 / 3, atol=0.02)
        self.assertLess(angles(data[:, :3], normals).max(), 0.001)

    def test_ellipsoid(self):
        axes = np.array([1.6, 1, 0.65])
        data = generate_sphere_data(200, axes=axes, noise=0)
        points, normals = data[:, :3], data[:, 3:]
        np.testing.assert_allclose(((points / axes) ** 2).sum(axis=1), 1, atol=1e-6)
        self.assertLess(angles(points / axes**2, normals).max(), 0.001)
        self.assertGreater(angles(points, normals).mean(), 20)
        with self.assertRaises(ValueError):
            generate_sphere_data(axes=[1, 0, 1])

    def test_oriented_error(self):
        values = [[1, 0, 0], [0, 2, 0], [-3, 0, 0], [0, 0, 0]]
        np.testing.assert_allclose(angles(values, [[1, 0, 0]] * 4), [0, 90, 180, 180])

    def test_invalid_data(self):
        for values in (np.zeros((10, 5)), np.zeros((10, 6)), np.full((10, 6), np.nan)):
            np.save(self.path, values)
            with self.assertRaises(ValueError):
                PointwiseDataset(self.path)
        np.save(self.path, generate_sphere_data(9))
        with self.assertRaises(ValueError):
            NIFDataModule(self.path).setup()

    def test_disjoint_reproducible_split(self):
        np.save(self.path, generate_sphere_data(103))
        dm = NIFDataModule(self.path)
        dm.setup()
        groups = [
            dm.train_dataset.indices,
            dm.val_dataset.indices,
            dm.test_dataset.indices,
        ]
        self.assertEqual([len(group) for group in groups], [83, 10, 10])
        self.assertEqual(sorted(i for group in groups for i in group), list(range(103)))
        dm.setup()
        self.assertEqual(groups[-1], dm.test_dataset.indices)

    def test_train_reload_and_plot(self):
        np.save(self.path, generate_sphere_data(200))
        cfg = {
            "shape_net": {"output_dim": 3},
            "parameter_net": {"input_dim": 3, "depth": 1, "width": 8},
            "data_path": str(self.path),
            "output": str(self.root),
            "n_feature": 3,
            "n_target": 3,
            "batch_size": 32,
            "epochs": 2,
        }
        train_nif(cfg)
        report = json.loads((self.root / "metrics.json").read_text())
        self.assertEqual(report["counts"]["test"], 20)
        model = NIFModule.load_from_checkpoint(
            self.root / "best.ckpt", map_location="cpu", weights_only=True
        )
        with np.load(self.root / "test.npz") as saved, torch.inference_mode():
            np.testing.assert_allclose(
                model(torch.from_numpy(saved["points"])).numpy(),
                saved["predicted"],
                atol=1e-6,
            )
            self.assertAlmostEqual(
                saved["learned_deg"].mean(), report["network"]["mean_deg"]
            )
        normals = predict(self.root / "best.ckpt", np.eye(3))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
        with self.assertRaises(ValueError):
            predict(self.root / "best.ckpt", np.eye(4))
        plot_results(self.root, self.root / "plot.png")
        self.assertTrue((self.root / "plot.png").read_bytes().startswith(b"\x89PNG"))
