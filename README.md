# NIFv2 · Learning surface normals from 3D points

On a sphere centred at the origin, the outward normal points straight away from the centre. Stretch the sphere into an ellipsoid and that shortcut breaks down. This PyTorch Lightning experiment trains a small residual network to predict the normal from a single XYZ coordinate, then compares it with the radial shortcut on held-out points.

![Ellipsoid experiment showing target and predicted normals alongside an angular error distribution](results.png)

## Reproduce the figure

Use Python 3.11 and a virtual environment. Training defaults to CPU, and plotting works without a display.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python generate_data.py --axes 1.6 1 0.65 --output runs/ellipsoid.npy
python main.py --data runs/ellipsoid.npy --output runs/ellipsoid
python visualize_results.py --run runs/ellipsoid
```

Open `runs/ellipsoid/results.png`. Look near the shoulders of the ellipse. The orange arrows point away from the origin, while the green arrows track the direction perpendicular to the surface.

To run the original sphere task with freshly generated points, use the defaults.

```sh
python main.py
python visualize_results.py
```

## Measured results

Each row uses a separate model trained for 10 epochs with batch size 128 and seed 42. Each cloud has 8,000 training, 1,000 validation and 1,000 test points. The checkpoint with the lowest validation mean squared error is evaluated on the test split.

| Surface | Network mean error | Network 95th percentile | Radial mean error |
|---|---:|---:|---:|
| Unit sphere | 0.77° | 1.47° | 0.00° |
| Ellipsoid (1.6, 1, 0.65) | 1.20° | 2.35° | 30.15° |

Measured on Apple Silicon using CPU, Python 3.11, PyTorch 2.16.0, PyTorch Lightning 2.6.6 and NumPy 2.4.6. Repeating the ellipsoid run on that setup produced identical scores. Results may vary across versions and accelerators. Pass `--accelerator mps`, `cuda` or `auto` to change the training device.

**What this measures.** The network interpolates directions for unseen points from the same shape and coordinate frame. A rotated, translated or unfamiliar object requires separate evaluation. When the semi-axes are known, the analytic gradient gives the exact ellipsoid direction.

## Use the trained model

After training the sphere, predict normals at the three positive axis endpoints.

```sh
python -c "import numpy as np; np.save('runs/xyz.npy', np.eye(3))"
python predict.py runs/xyz.npy
python -c "import numpy as np; print(np.load('runs/normals.npy').round(3))"
```

The result is an N × 3 array of unit vectors in input order. Use `--checkpoint runs/ellipsoid/best.ckpt` for points in the ellipsoid's coordinate frame. The sphere run above produced this first row for the point (1, 0, 0).

```text
[1.000  -0.007   0.010]
```

## How the experiment works

- **Data** · Draw uniform directions on the sphere, scale by the semi-axes, then multiply each point by an independent radius drawn uniformly from [0.9, 1.1]. Adjust with `--noise`, `--samples` or `--seed`. The stretched points have uneven surface density.
- **Labels** · For semi-axes (a, b, c), normalize (x/a², y/b², z/c²). The positive radial perturbation leaves this direction unchanged.
- **Model** · Three inputs feed a 64-wide ReLU layer, four residual blocks, a 32-wide bottleneck and a three-component output. Adam minimizes component-wise mean squared error.
- **Evaluation** · The angle uses the cross product magnitude and signed dot product. A reversed vector scores 180°. Zero vectors receive the same penalty. Inference normalizes the output and rejects undefined directions.

For your own labelled cloud, provide a numeric NumPy `.npy` matrix with at least ten rows and six finite columns in order `x y z nx ny nz`. Each target must be a unit normal. The split is random by row. Keep repeated points and related scans in mind when interpreting the test errors.

Each run writes `best.ckpt`, `metrics.json` and `test.npz` under its output directory. The archive contains test points, labels, raw predictions and per-point errors. Plotting reads only that archive. Choose a fresh `--output` directory to preserve previous runs. The original `sphere_data.npy` is still usable via `--data sphere_data.npy`.

## Tests

```sh
python -m unittest discover -s tests -v
```

The suite checks geometry, invalid inputs, reproducible disjoint splits, oriented errors and a CPU training run through checkpoint reload, inference and PNG generation.
