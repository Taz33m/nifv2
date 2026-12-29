"""Fit an error predictor on procedurally generated height fields, CPU only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nif_torch.adaptive import SCALES, candidates


def training_cloud(rng, n, index):
    """Random superpositions of waves, optionally folded, noisy or layered."""
    xy = rng.uniform(-1, 1, (n, 2))
    if index % 5 == 1:
        spacing = rng.uniform(0.05, 0.2)
        xy[:, 1] = spacing * (np.rint(xy[:, 1] / spacing) + rng.normal(0, 0.015, n))
    waves = rng.normal(size=(2, 3)) * rng.uniform(0.8, 4)
    amplitudes = rng.uniform(0.04, 0.25, 3)
    phase = xy @ waves + rng.uniform(-np.pi, np.pi, 3)
    z = np.sin(phase) @ amplitudes
    slopes = (np.cos(phase) * amplitudes) @ waves.T
    if index % 4 == 1:
        axis = rng.normal(size=2)
        coord = xy @ axis - rng.uniform(-0.4, 0.4)
        z += np.abs(coord)
        slopes += np.sign(coord[:, None]) * axis
    if index % 4 == 2:
        z += rng.choice([-1, 1], n) * rng.uniform(0.01, 0.09)
    points = np.column_stack((xy, z))
    if index % 4 == 3 or rng.random() < 0.3:
        points += rng.normal(size=points.shape) * 10 ** rng.uniform(-3.5, -1.5)
    target = np.column_stack((-slopes, np.ones(n)))
    return points, target / np.linalg.norm(target, axis=1, keepdims=True)


def train(output, seed=71, clouds=48, n=1536, epochs=30):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples, labels = [], []
    for index in range(clouds):
        points, truth = training_cloud(rng, n, index)
        axes, features = candidates(points)
        sine = np.linalg.norm(np.cross(axes, truth[:, None, :]), axis=2)
        errors = np.degrees(np.arcsin(np.clip(sine, 0, 1)))
        samples.append(features)
        labels.append(np.log(errors + 0.01))
    x, y = map(np.concatenate, (samples, labels))
    mean, std = x.mean(0), x.std(0).clip(min=1e-6)
    x = torch.tensor((x - mean) / std, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.ReLU(),
        nn.Linear(32, 24),
        nn.ReLU(),
        nn.Linear(24, y.shape[1]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(epochs):
        for ids in torch.randperm(len(x)).split(512):
            loss = nn.functional.smooth_l1_loss(model(x[ids]), y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    # Plain arrays let the geometry tool run without importing PyTorch or
    # loading a pickle. All inference weights are inspectable.
    params = {
        "training": dict(seed=seed, clouds=clouds, points_per_cloud=n, epochs=epochs),
        "scales": SCALES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": [
            {"weight": layer.weight.tolist(), "bias": layer.bias.tolist()}
            for layer in model
            if isinstance(layer, nn.Linear)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(params, allow_nan=False) + "\n")
    print(f"Wrote selector trained on {len(x):,} patches to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/selector.json"))
    args = parser.parse_args()
    train(args.output)
