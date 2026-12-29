# What happens when the cloud moves?

[Interactive comparison](https://taz33m.github.io/nifv2/) · [Run locally](../README.md#reproduce-the-comparison) · [Data generator](../nif_torch/surfaces.py)

The paired experiment has a simple check. Predict a normal at a point, rotate the normal by the known rotation, and compare that axis with a fresh prediction after moving the entire cloud. This tests whether the estimator follows the object even without reference labels. A consistently wrong estimator could pass, so we also compare against exact normals.

The [motion CSV](../results/motion.csv) contains the pointwise angular differences summarized by seed and method. Maximum drift of the local estimators rounds to zero at six decimal places. The coordinate network's mean drift ranges from 51.19° to 51.72°.

## Inputs and scoring

- **XYZ control.** The [original training procedure](original.md) uses 10,000 labelled samples from one ellipsoid, axes (1.6, 1, 0.65), seed 42 and 10% radial jitter. The validation checkpoint comes from 10 epochs on CPU. The 1.20° original oriented test error uses its own 1,000 held-out rows. The transfer suite uses fresh clouds.
- **Local methods.** All can see the entire test cloud's coordinates. The XYZ model sees one row at a time. Only the scorer sees test normals. All local methods include the query in k. Fixed baselines use both PCA and quadratic fits at each of four sizes. Unsuffixed `pca` and `quadric` in the CSV mean k = 32.
- **Metric.** For unit axes u and v, unsigned error is atan2(‖u × v‖, |u · v|) in degrees. Invalid directions fail scoring. The same convention applies to the XYZ network here. The original training report counts a reversed vector as 180°.
- **Comparison.** Each [row](../results/benchmark.csv) summarizes one seed, case and method. Average the 24 means per method for the headline result. Seeds are 2027, 2028 and 2029. Each cloud has 4,096 points. The cases include deliberate pairs, so these are descriptive results on related synthetic inputs. Counts are not independent trials. The original network is trained once across all three runs.
- **Environment.** Reference tables were generated with Python 3.11.12, NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.16.0 and Lightning 2.6.6 on Apple Silicon CPU. Actions retrains the control on Linux. Numerical results can vary by toolchain and CPU.

Every shape uses analytic labels. The clean ellipsoid uses stretched uniform sphere directions. Its paired copy is rotated 60° about y and translated by (1.25, −0.75, 0.5). The noisy copy adds independent coordinate noise with σ = 0.01, retaining the original reference directions. The torus uses major radius 1 and tube radius 0.35. A saddle is sampled uniformly in xy and again along jittered rows. The fold excludes the exact seam. Two rippled sheets have a vertical gap of 0.06. The [fixture tests](../tests/test_surfaces.py) check the formulas and pairings.

## The selector

[Local fits](../nif_torch/geometry.py) use a k-d tree. PCA takes the smallest eigenvector of centered neighborhood covariance. In the PCA frame a quadratic height fit estimates both slopes at the query. An ill-conditioned design falls back to PCA. A neighborhood without a unique tangent plane raises a row-specific error. Equal-distance ties at the cutoff use row index, so permuting a regular grid can change the selected neighbors.

The [training script](../train_selector.py) creates 48 independent wave fields of 1,536 points, with variants for folds, layers, noise and uneven density. The model sees 73,728 patches. These synthetic conditions deliberately cover similar failure modes to the tests. No test rows or scan data enter training.

The [selector](../nif_torch/adaptive.py) takes 43 scalar features. Twelve describe normalized patch spreads, three compare radii and 28 compare pairs of candidate axes. Features are logged and standardized. A 43 → 32 → 24 → 8 ReLU network predicts log(error in degrees + 0.01) with smooth L1 loss. AdamW trains it for 30 epochs with seed 71. For inference we weight each axis by exp(−3 × predicted log error) and take the dominant eigenvector of the weighted sum of outer products. This makes arbitrary sign flips irrelevant. The weights are a heuristic, with no probability calibration.

To retrain without replacing the [bundled weights](../nif_torch/selector.json), run these from the repository root.

```sh
python train_selector.py --output runs/selector.json
python benchmark.py --weights runs/selector.json --output runs/retrained --density-sweep
```

Omitting `--checkpoint` runs just the local methods. Run `python benchmark.py --help` to change point count or seeds. Use at least 128 points per cloud.

## When a neighborhood stops being local

A sparse torus exposed a failure. At 256 points the largest fit spans half the cloud. The selector can prefer a plane through opposite sides of the object. We tested support limits on seeds 2027–2029 and chose to blend only candidates with k ≤ N/16. Below 512 points the output falls back to the 16-point quadratic. All scales remain available as network features. This rule assumes one object per cloud.

The [density sweep](../results/density.csv) reruns all eight cases on three different seeds, 2030–2032. These are new samples of the same shape families. Each entry below is a mean unsigned error in degrees.

| Points | All cases, uncapped | All cases, capped | Torus, uncapped | Torus, capped |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 14.56 | 6.74 | 44.97 | 21.16 |
| 256 | 7.95 | 3.34 | 40.24 | 6.18 |
| 512 | 2.26 | 2.06 | 2.28 | 2.13 |
| 1,024 | 1.44 | 1.41 | 0.94 | 0.93 |
| 1,536 | 1.19 | 1.21 | 0.59 | 0.59 |
| 2,048 | 1.00 | 1.00 | 0.43 | 0.43 |
| 4,096 | 0.83 | 0.83 | 0.20 | 0.20 |

At 1,536 points the rule costs about 0.02° on average. At 128 points the torus is still unreliable. At 2,048 and above every candidate is eligible, so the two outputs are identical by construction. The default 4,096-point table uses the original three seeds.

## Real range images

The optional scan check uses ten original Cyberware range grids from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), courtesy of the Stanford Computer Graphics Laboratory. See Stanford's usage terms. The archive stays local. The demo contains only synthetic cases.

```sh
mkdir -p runs
curl -fL https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz -o runs/bunny.tar.gz
python scan_check.py runs/bunny.tar.gz > runs/stanford.csv
```

[The reader](../scan_check.py) verifies the archive checksum and reads each raw grid separately. The estimators get all XYZ samples without grid connectivity. A second calculation uses the cross product of right-minus-left and down-minus-up neighbors to form a reference. We exclude incomplete crosses, edges over three median edge lengths along their grid axis and nearly parallel differences with sine below 0.1.

Of 362,272 vertices, 11,196 lacked a complete cross and 25,738 crossed a jump. None of the remaining crosses were degenerate. On 325,338 scored points the weighted mean disagreement was 4.57° for PCA, 4.41° for the quadratic and 4.37° for the adaptive fit. Both fixed methods used 32 points. The adaptive fit had the lowest mean in eight scans. The quadratic had the lowest 95th percentile in all ten. [Per-scan counts and errors](../results/stanford.csv) include the two mean losses on bun090 and bun315.

This reference shares the scan's measurement noise. The exclusions remove many difficult boundaries. The comparison measures agreement on one object, and cannot establish accuracy against a ground-truth mesh.

## Independent checks

`python -m unittest discover -s tests -v` covers analytic labels, degeneracy, rigid motion, scale, sign flips, training, checkpoint replay, file handling and the grid proxy. To check the built site after the [full comparison](../README.md#reproduce-the-comparison), run the following.

```sh
python -m pip install playwright
python -m playwright install chromium --only-shell
python tests/check_demo.py
```

The browser test recomputes every displayed angle from the shorter chord between unit vectors, exercises the linked views and checks narrow screens. The [workflow](../.github/workflows/checks.yml) also builds an unlabelled cloud and checks that it has no accuracy panel.

For background, see the [PCL normal estimation guide](https://pointclouds.org/documentation/tutorials/normal_estimation.html) on neighborhood size and orientation, [PCPNet](https://arxiv.org/abs/1710.04954) on local multiscale learning and [DeepFit](https://arxiv.org/abs/2003.10826) on learned point weights for polynomial fitting. NIFv2 weights already fitted normal axes. The results here do not compare trained implementations of those papers.
