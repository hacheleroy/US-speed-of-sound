# Can a learned correction preserve the measured part of a map?

**Yes, but preserving predicted delays cannot detect a bad prior.** We trained a small network on synthetic inclusions. Keeping its correction in the null space of the transmission operator improved the maps on fresh inclusions. Applying the same network to Gaussian fields increased the error, even though the predicted delays barely moved.

![First held-out inclusion and Gaussian field, with the baseline, unconstrained network and projected network. All panels use the same speed scale.](../results/learned_maps/examples.png)

## Paired test

Each entry is the average of 256 image-level speed RMSEs in m/s. All methods use the same noisy data for each map. The last two columns report RMS delay residuals in ns over all rays and maps.

| Correction to Gaussian estimate | Inclusions | Gaussian fields | Delays, inclusions | Delays, fields |
|---|---:|---:|---:|---:|
| None | 10.50 | **18.02** | 2.92 | 4.03 |
| Linear | 10.40 | 18.18 | 10.70 | 15.01 |
| Linear, projected | 10.43 | 18.05 | 2.92 | 4.03 |
| Neural | 8.45 | 19.41 | 29.34 | 34.10 |
| Neural, projected | **8.11** | 18.65 | 2.92 | 4.03 |

Relative to the Gaussian estimate, the projected network changed mean RMSE by **−2.39 m/s** on inclusions (95% interval −2.49 to −2.26) and **+0.62 m/s** on Gaussian fields (+0.57 to +0.67). Intervals use 2,000 paired bootstrap resamples of whole maps, conditional on one fitted model. Two more fits with fresh training maps and initializations gave 8.25 and 8.20 m/s on the same inclusions, and 18.56 and 18.67 m/s on the same fields.

## What the network learns

1. Use the existing 32 × 32 straight-ray model with 16 transmitters and 16 receivers on opposite sides, one view and 10 ns Gaussian noise. Compute the Gaussian conditional mean of slowness perturbations, $x_0$.
2. Fit the residual $x-x_0$ on 384 maps containing two randomly rotated ellipses with opposite contrast. Share a 25 → 32 → 1 ReLU network across all 5 × 5 patches, with reflected padding and a linear output. Scale inputs and targets by 10 µs/m. Train for 40 epochs with Adam and batches of 1,024 patches. Ridge regression on identical features provides a linear control.
3. For an orthonormal basis $B$ of the row space of the 256 × 1,024 operator $A$, use $x_0+(I-BB^T)r$ for residual $r$. The largest absolute change in any predicted delay was below $3\times10^{-13}$ ns in the primary run. The baseline already fits noisy data approximately. Projection preserves that fit and does not force the residual to zero.
4. Convert slowness to speed after correction. Use independent map seeds 7100, 7101 and 7102 for primary training, inclusion testing and Gaussian testing. Each row of the figure shows the first test map of its group.

The Gaussian test matches the prior of the analytic baseline. Its texture differs from the training set. A sharp feature can be plausible under the training distribution and invisible to the measurements. The network supplies a point estimate only. A next test would compare multiple conditional samples along those invisible directions against known contrasts on held-out families of maps. This experiment uses transmission only.

## Reproduce on CPU

From the repository root with Python 3.12, run

```bash
python -m pip install -r requirements-ml.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python learned_maps.py
```

[Implementation](../learned_maps.py) · [Test cases](../test_learned_maps.py) · [Metrics, loss and repeat fits](../results/learned_maps/metrics.json)
