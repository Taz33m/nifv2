<p align="center"><img src="docs/wordmark.svg" width="190" alt="NIFv2"></p>
<p align="center"><strong>Estimate surface normals from an XYZ point cloud and inspect where they go wrong.</strong></p>
<p align="center">
  <a href="https://taz33m.github.io/nifv2/"><strong>Open the 3D comparison ↗</strong></a> ·
  <a href="#try-your-own-cloud">Use your data</a> ·
  <a href="docs/benchmark.md">Benchmark protocol</a> ·
  <a href="docs/original.md">Original network</a>
</p>

[![The same moved ellipsoid in two linked views. Mean unsigned error is 51.89 degrees for the XYZ network and 0.22 degrees for the adaptive fit.](docs/comparison.png)](https://taz33m.github.io/nifv2/)

**Move an object and its normals should move with it.** The original network learned which way an ellipsoid faces at each coordinate. On 4,096 fresh points it averaged 1.09° of error. Rotate the same object 60° and translate it, and the error jumps to 51.89°. The adaptive fit uses nearby points and stays at 0.22° in both poses.

[Open the comparison](https://taz33m.github.io/nifv2/), pick a point and switch between **Clean ellipsoid** and **Moved ellipsoid**. The point number stays fixed. Then choose **Sharp crease** and **Worst point · B** to see a large error that the average hides.

## Try your own cloud

Use Python 3.11. The bundled model runs locally with NumPy and SciPy. Try a labelled example first.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26,<3' 'scipy>=1.12,<2'
python cloud.py --example crease --output runs/fold
```

Open `runs/fold/index.html` in a browser. Drag either cloud to rotate both. Adjust the dot size or turn on **Show normals** to see the estimated directions across the surface. Click a percentage to isolate that error range. The solid line shows the reference and the dashed line shows the estimate.

For your own scan, supply at least 128 finite XYZ rows in a whitespace-delimited file, headerless CSV or numeric NumPy array. Optional columns 4–6 must be unit reference normals in the same row order. They are used only for scoring.

```sh
python cloud.py scan.xyz --output runs/scan
```

| Output | Contents |
| --- | --- |
| `normals.npy` | One unit vector per input row, in order |
| `normals.xyz` | Six columns, x y z nx ny nz |
| `index.html` | Self-contained comparison with PCA and a quadratic fit |
| `scores.csv` | Full-cloud errors when reference normals are supplied |

Use a new output directory for each run. The inspector samples up to 8,192 points and shows the original row for sampled data. Exports and CSV scores include every row. With no reference, **Largest gap** finds a disagreement between methods. Both methods could still be wrong.

**Direction matters.** A local surface determines a perpendicular line. Either sign is valid here, so errors range from 0° to 90°. For a single scan, add `--viewpoint X Y Z` to face the normals toward the scanner. This does not recover a globally consistent inside and outside for a merged scan.

## What changed

At each point, NIFv2 fits planes and quadratic surfaces to neighborhoods of 16, 32, 64 and 128 points. A small network looks at the shape of each neighborhood and how much the fits disagree. It gives the better candidates more weight. A size limit keeps large fits from spanning most of a sparse object.

Mean unsigned error in degrees, averaged over three seeds with 4,096 points per case. The [demo](https://taz33m.github.io/nifv2/) shows the first seed. Lower is better.

| Case | XYZ network | PCA · 32 | Quadratic · 32 | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Clean ellipsoid | 1.09 | 1.19 | 0.42 | 0.23 |
| Same points after motion | 51.58 | 1.19 | 0.42 | 0.23 |
| Torus | 40.02 | 2.18 | 0.36 | 0.20 |
| Saddle | 74.73 | 0.64 | 0.04 | 0.02 |
| Saddle along scan lines | 74.69 | 17.38 | 0.12 | 0.06 |
| Sharp crease | 60.99 | 1.56 | 1.53 | 1.24 |
| Noisy ellipsoid | 1.46 | 2.14 | 1.95 | 1.61 |
| Two thin sheets | 67.33 | 10.98 | 12.11 | 3.25 |

Across the eight cases the adaptive fit averaged **0.855°**. The best single configuration among eight fixed fits was a 64-point quadratic at **1.493°**. On a clean ellipsoid, a 16-point quadratic wins. On the noisy ellipsoid the original network still beats the adaptive fit.

**Where to be careful.** The first crease has a median error of 0° and a 99th percentile of 39.06°. With ten [Stanford Bunny range scans](https://graphics.stanford.edu/data/3Dscanrep/), the adaptive fit was slightly closer to a grid-derived reference on average, but the 32-point quadratic had a better 95th percentile on every scan. The grid is a proxy. The true scan normals are unknown.

[All fits and seeds](results/benchmark.csv) · [Motion check](results/motion.csv) · [Density sweep](results/density.csv) · [Scan results](results/stanford.csv)

## Reproduce the comparison

Run from the repository root. This trains the original coordinate network, uses the bundled selector and builds the inspector at `runs/report/index.html`.

```sh
python -m pip install -r requirements.txt
python generate_data.py --axes 1.6 1 0.65 --output runs/control.npy
python main.py --data runs/control.npy --output runs/control
python benchmark.py --checkpoint runs/control/best.ckpt --density-sweep
python -m unittest discover -s tests -v
```

The [protocol](docs/benchmark.md) covers retraining the selector, inspecting sparse failures and repeating the scan check. The [original sphere and ellipsoid study](docs/original.md) retains its oriented 0–180° scores, training commands and checkpoint inference.
