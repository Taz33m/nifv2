"""Train on a sphere or a labelled point cloud, then score held-out normals."""

import argparse
from pathlib import Path

import torch

from generate_data import generate_sphere_data
from train import train_nif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="N x 6 .npy file. Omit to generate a sphere."
    )
    parser.add_argument("--output", type=Path, default=Path("runs/sphere"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--accelerator", choices=["cpu", "auto", "cuda", "mps"], default="cpu"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive epochs and batch size and a seed in [0, 2^32)")
    if args.accelerator == "cpu":
        torch.set_num_threads(1)
    if args.data is None:
        import numpy as np

        args.output.mkdir(parents=True, exist_ok=True)
        args.data = args.output / "sphere.npy"
        np.save(args.data, generate_sphere_data(seed=args.seed))
    train_nif(
        {
            "shape_net": {"output_dim": 3},
            "parameter_net": {
                "input_dim": 3,
                "width": 64,
                "depth": 4,
                "bottleneck_size": 32,
                "activation": "ReLU",
            },
            "n_feature": 3,
            "n_target": 3,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "seed": args.seed,
            "data_path": str(args.data),
            "output": str(args.output),
            "accelerator": args.accelerator,
        }
    )


if __name__ == "__main__":
    main()
