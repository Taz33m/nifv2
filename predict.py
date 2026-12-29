"""Estimate unit normals for new XYZ points using a trained checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch

from nif_torch.models.nif import NIFModule


@torch.inference_mode()
def predict(checkpoint, points):
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) == 0
        or points.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected a non-empty N x 3 matrix of real XYZ coordinates")
    coords = torch.tensor(points, dtype=torch.float32)
    if not torch.isfinite(coords).all():
        raise ValueError("Invalid input coordinates")
    model = NIFModule.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=True
    )
    model.eval()
    raw = torch.cat([model(batch) for batch in coords.split(4096)])
    length = raw.norm(dim=1, keepdim=True)
    if not torch.isfinite(length).all() or (length == 0).any():
        raise ValueError("Undefined direction in network output")
    return (raw / length).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/sphere/best.ckpt")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/normals.npy"))
    args = parser.parse_args()
    normals = predict(args.checkpoint, np.load(args.points, allow_pickle=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, normals)
    print(f"Wrote {len(normals):,} unit normals to {args.output}")
