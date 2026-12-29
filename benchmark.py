"""Benchmark rigid motion and shape transfer, then build the offline inspector."""

import argparse
from pathlib import Path


from nif_torch.adaptive import WEIGHTS, compare
from nif_torch.report import scene, summary, unsigned_angles, write_csv, write_viewer
from nif_torch.surfaces import POSE_ROTATION, cases


def benchmark(
    output, checkpoint=None, weights=WEIGHTS, seeds=(2027, 2028, 2029), n=4096
):
    output.mkdir(parents=True, exist_ok=True)
    rows, gallery, drift = [], [], []
    if checkpoint:
        import torch
        from predict import predict

        torch.set_num_threads(1)
    for seed in seeds:
        for case in cases(n, seed):
            estimates = compare(case.points, weights=weights, sweep=True)
            if checkpoint:
                estimates["xyz"] = predict(checkpoint, case.points).astype(float)
            errors = {k: unsigned_angles(v, case.truth) for k, v in estimates.items()}
            for method, values in errors.items():
                rows.append(
                    dict(seed=seed, case=case.key, method=method, **summary(values))
                )
            if case.key == "ellipsoid":
                original = estimates
            if case.key == "posed":
                for method, v in estimates.items():
                    delta = unsigned_angles(v, original[method] @ POSE_ROTATION.T)
                    drift.append(dict(seed=seed, method=method, **summary(delta)))
            if seed == seeds[0]:
                gallery.append(scene(*case, estimates, errors))
                print(
                    f"{case.title:20}  "
                    + "  ".join(
                        f"{k} {errors[k].mean():6.3f}°"
                        for k in ("xyz", "pca", "quadric", "adaptive")
                        if k in errors
                    )
                )
    write_csv(output / "benchmark.csv", rows)
    write_csv(output / "motion.csv", drift)
    write_viewer(output / "index.html", gallery)
    return rows, drift


def density_sweep(output, weights=WEIGHTS):
    """Check the support cap on new seeds, separate from the main comparison."""
    rows = []
    for n in (128, 256, 512, 1024, 1536, 2048, 4096):
        for seed in (2030, 2031, 2032):
            for case in cases(n, seed):
                pred = compare(case.points, weights=weights, sweep=True)
                for k in ("quadric16", "uncapped", "adaptive"):
                    values = unsigned_angles(pred.get(k, pred["adaptive"]), case.truth)
                    rows.append(
                        dict(seed=seed, case=case.key, method=k, **summary(values))
                    )
    write_csv(output / "density.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Original ellipsoid XYZ model (optional)"
    )
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="Selector JSON")
    parser.add_argument("--output", type=Path, default=Path("runs/report"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    parser.add_argument("--points", type=int, default=4096, help="Points per cloud")
    parser.add_argument(
        "--density-sweep",
        action="store_true",
        help="Also test 128–4096 points on three separate seeds",
    )
    args = parser.parse_args()
    if (
        args.points < 128
        or min(args.seeds) < 0
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Use >=128 points and distinct nonnegative seeds")
    benchmark(args.output, args.checkpoint, args.weights, args.seeds, args.points)
    if args.density_sweep:
        density_sweep(args.output, args.weights)
    print(f"Open {args.output / 'index.html'}")
