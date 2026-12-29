import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from nif_torch.adaptive import WEIGHTS, _combine, _predict, candidates, compare
from nif_torch.geometry import estimate
from nif_torch.report import unsigned_angles
from nif_torch.surfaces import cases
from train_selector import train


class AdaptiveTests(unittest.TestCase):
    def test_origin_scale_rotation_and_order(self):
        rng = np.random.default_rng(43)
        points = next(cases(2305)).points
        pose, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        order = rng.permutation(len(points))
        a = compare(points)["adaptive"]
        b = compare((points[order] @ pose + 4) * 1e-100)["adaptive"]
        self.assertLess(unsigned_angles(a[order] @ pose, b).max(), 1e-7)

    def test_sweep_matches_fits(self):
        points = next(cases(128)).points
        predictions = compare(points, sweep=True)
        self.assertEqual(len(predictions), 10)
        for k in (16, 32, 64, 128):
            for method in ("pca", "quadric"):
                name = method if k == 32 else f"{method}{k}"
                ref = estimate(points, k, method)
                self.assertLess(unsigned_angles(predictions[name], ref).max(), 1e-10)
        with self.assertRaisesRegex(ValueError, "128"):
            compare(points[1:])

    def test_sparse_clouds_use_local_support(self):
        torus = list(cases(256, seed=41))[2]
        pred = compare(torus.points, sweep=True)
        np.testing.assert_array_equal(pred["adaptive"], pred["quadric16"])
        self.assertLess(unsigned_angles(pred["adaptive"], torus.truth).mean(), 10)
        self.assertGreater(unsigned_angles(pred["uncapped"], torus.truth).mean(), 30)

    def test_sign_invariance_and_tie_break(self):
        axes = np.array([np.eye(3), np.eye(3)])
        scores = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 1.0]])
        ref = np.eye(3)[:2]
        for flip in (np.ones(3), np.array([-1, 1, -1])):
            result = _combine(axes * flip[None, :, None], scores)
            np.testing.assert_allclose(unsigned_angles(result, ref), 0)

    def test_exported_mlp_matches_torch(self):
        _, features = candidates(next(cases(128)).points)
        model = json.loads(WEIGHTS.read_text())
        x = torch.tensor((features - model["mean"]) / model["std"], dtype=torch.float32)
        for i, layer in enumerate(model["layers"]):
            if i:
                x = x.relu()
            x = torch.nn.functional.linear(
                x, torch.tensor(layer["weight"]), torch.tensor(layer["bias"])
            )
        np.testing.assert_allclose(_predict(model, features), x.numpy(), atol=1e-5)
        model["layers"][-1]["bias"] = [0.0]
        with self.assertRaises(ValueError):
            _predict(model, features)

    def test_training_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.json"
            train(path, clouds=2, n=128, epochs=1)
            est = compare(next(cases(128)).points, path)["adaptive"]
            np.testing.assert_allclose(np.linalg.norm(est, axis=1), 1)

    def test_unseen_pose_and_noise(self):
        clouds = {c.key: c for c in cases(4096, seed=911)}
        for key, max_mean in (
            ("posed", 0.4),
            ("torus", 0.45),
            ("noisy", 2.2),
            ("sheets", 4.5),
        ):
            with self.subTest(key=key):
                case = clouds[key]
                pred = compare(case.points)["adaptive"]
                self.assertLess(unsigned_angles(pred, case.truth).mean(), max_mean)
