"""Plot held-out predictions without loading a checkpoint or needing a display."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(run, output):
    with np.load(Path(run) / "test.npz", allow_pickle=False) as data:
        points, target, predicted = (data[k] for k in ("points", "truth", "predicted"))
        learned, radial = data["learned_deg"], data["radial_deg"]

    ink, muted, pale = "#142A43", "#51667E", "#D7E1E7"
    teal, orange = "#007B72", "#C05228"
    fig = plt.figure(figsize=(14, 6.4), facecolor="#F7FAFC")
    fig.text(
        0.045,
        0.905,
        "How closely do the normals match?",
        fontsize=24,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.045,
        0.842,
        f"{len(points):,} held-out points     /     Lower angular error is better",
        fontsize=13,
        color=muted,
    )
    fig.text(
        0.045,
        0.720,
        "01    Direction near the XZ plane",
        fontsize=15,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.536,
        0.720,
        "02    Angular error across all test points",
        fontsize=15,
        weight="bold",
        color=ink,
    )

    # Draw a thin slice to keep rear-facing vectors from obscuring the front.
    section = fig.add_axes([0.035, 0.208, 0.44, 0.47], frameon=False)
    slice_ids = np.argsort(np.abs(points[:, 1]))[: max(1, len(points) // 8)]
    coords = points[slice_ids][:, [0, 2]]
    section.scatter(*coords.T, color="#A1B5C4", s=9)
    angle = np.arctan2(coords[:, 1], coords[:, 0])
    landmarks = np.linspace(-np.pi, np.pi, 18, endpoint=False)
    subset = slice_ids[np.unique(np.abs(angle[:, None] - landmarks).argmin(axis=0))]
    length = max(np.ptp(coords, axis=0).max(), 1e-3) * 0.085
    for normals, color, width in (
        (points, orange, 0.004),
        (target, ink, 0.009),
        (predicted, teal, 0.004),
    ):
        unit = normals[subset] / np.maximum(
            np.linalg.norm(normals[subset], axis=1, keepdims=True), 1e-10
        )
        section.quiver(
            points[subset, 0],
            points[subset, 2],
            unit[:, 0],
            unit[:, 2],
            angles="xy",
            scale_units="xy",
            scale=1 / length,
            width=width,
            color=color,
        )
    section.set_aspect("equal")
    section.margins(0.27)
    section.axis("off")
    for x, text, color in (
        (0.048, "Target", ink),
        (0.169, "Network", teal),
        (0.315, "Radial", orange),
    ):
        fig.text(x, 0.115, "●  " + text, color=color, weight="bold", fontsize=12)

    chart = fig.add_axes([0.576, 0.28, 0.373, 0.365], facecolor="none")
    limit = max(radial.max(), learned.max(), 1) * 1.04
    for errors, color in ((radial, orange), (learned, teal)):
        chart.step(
            np.r_[0, np.sort(errors), limit],
            np.r_[np.arange(len(errors) + 1) * 100 / len(errors), 100],
            color=color,
            linewidth=2.5,
            where="post",
        )
    chart.set_xlim(-0.02 * limit, limit)
    chart.set_ylim(0, 105)
    chart.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    chart.grid(axis="y", color=pale)
    chart.set_axisbelow(True)
    chart.spines[:].set_visible(False)
    chart.tick_params(colors=muted, labelsize=11, length=0, pad=8)
    chart.set_xlabel("Error threshold (degrees)", labelpad=9, color=muted, fontsize=11)
    fig.text(
        0.538,
        0.115,
        f"Network mean   {learned.mean():.2f}°",
        color=teal,
        weight="bold",
        fontsize=12,
    )
    fig.text(
        0.775,
        0.115,
        f"Radial mean   {radial.mean():.2f}°",
        color=orange,
        weight="bold",
        fontsize=12,
    )
    fig.text(
        0.045,
        0.039,
        "Arrows show projected directions. The curve gives the share of points at or below each threshold.",
        color=muted,
        fontsize=11,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/sphere"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.run / "test.npz").exists():
        parser.error(f"Missing {args.run / 'test.npz'}. Run main.py first.")
    destination = args.output or args.run / "results.png"
    plot_results(args.run, destination)
    print(f"Wrote {destination}")
