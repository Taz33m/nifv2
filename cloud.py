"""Estimate normals on a single XYZ cloud and inspect the result offline."""

import argparse
from pathlib import Path

import numpy as np

from nif_torch.adaptive import compare
from nif_torch.geometry import orient_toward
from nif_torch.report import scene, summary, unsigned_angles, write_csv, write_viewer
from nif_torch.surfaces import cases


def load_cloud(path):
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
    else:
        data = np.loadtxt(
            path, delimiter="," if path.suffix.lower() == ".csv" else None, ndmin=2
        )
    if (
        not isinstance(data, np.ndarray)
        or data.ndim != 2
        or data.shape[1] not in (3, 6)
        or data.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected an N x 3 XYZ or N x 6 XYZ + unit normal matrix")
    points = data[:, :3].astype(float)
    truth = data[:, 3:].astype(float) if data.shape[1] == 6 else None
    return points, truth


def export(points, truth, output, viewpoint=None, title="Point cloud"):
    estimates = compare(points)
    description = "Normal signs are arbitrary."
    if viewpoint is not None:
        estimates = {
            k: orient_toward(points, v, viewpoint) for k, v in estimates.items()
        }
        description = "Exported normals face the supplied viewpoint where defined."
    errors = None
    if truth is not None:
        errors = {k: unsigned_angles(v, truth) for k, v in estimates.items()}
    item = scene("cloud", title, description, points, truth, estimates, errors)
    # A fresh directory prevents overwriting inputs and stale scores when a
    # previously labelled cloud is replaced by one without reference normals.
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "normals.npy", estimates["adaptive"])
    np.savetxt(
        output / "normals.xyz",
        np.column_stack((points, estimates["adaptive"])),
        fmt="%.17g",
    )
    if errors is not None:
        write_csv(
            output / "scores.csv",
            [dict(method=k, **summary(v)) for k, v in errors.items()],
        )
    write_viewer(output / "index.html", [item])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="Headerless .csv, .xyz, or .npy with 3 or 6 columns",
    )
    source.add_argument("--example", choices=[c.key for c in cases(2)])
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument(
        "--viewpoint",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Face normals toward one scanner",
    )
    args = parser.parse_args()
    try:
        if args.example:
            example = next(c for c in cases() if c.key == args.example)
            points, truth, title = example.points, example.truth, example.title
        else:
            points, truth = load_cloud(args.input)
            title = args.input.name
        export(points, truth, args.output, args.viewpoint, title)
    except FileExistsError:
        parser.error("Choose a new output directory to avoid overwriting files")
    except (ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print(
        f"Exported {len(points):,} normals to {args.output}. Open {args.output / 'index.html'}"
    )


if __name__ == "__main__":
    main()
