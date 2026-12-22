# Speed of sound from sparse ultrasound measurements

**22 December 2026 · Synthetic straight-ray transmission.** At equal measurement count, two orthogonal views reduced average map RMSE by 22.1% relative to a full-aperture single view. In this geometry two views with 256 rays also outperformed 1,024 rays collected from a single view. Access to opposite sides of the object is assumed.

![True speed, reconstructions and posterior uncertainty](results/tomography_maps.png)

## Results

| Geometry | Rays | Mean RMSE ± SE (m/s) | Coverage | Mean interval width (m/s) | Phantom RMSE ± SD (m/s) |
|---|---:|---:|---:|---:|---:|
| Central half · 16 × 16 | 256 | 20.19 ± 0.08 | 95.2% | 78.94 | 15.51 ± 0.13 |
| Full · 16 × 16 | 256 | 17.71 ± 0.07 | 95.2% | 69.88 | 12.47 ± 0.14 |
| Orthogonal · 2 × (8 × 16) | 256 | 13.80 ± 0.03 | 95.0% | 53.66 | 7.12 ± 0.11 |
| Full · 32 × 32 | 1,024 | 14.99 ± 0.07 | 95.1% | 58.99 | 11.66 ± 0.36 |

The first error column averages map RMSE across 256 prior draws with independent timing noise. Standard errors use fields as the sampling unit. Coverage averages the within-field fraction of true pixels in marginal 95% intervals. The separate phantom has abrupt inclusions at 1490 and 1590 m/s on a 1540 m/s background. The final column summarizes 128 new noise draws on this one phantom. A constant 1540 m/s reconstruction gives 20.73 m/s on the phantom. The maps show a separate noise draw. Only the matched simulations assess internal calibration.

## What one view cannot recover

Any laterally uniform depth profile with zero integrated slowness perturbation gives zero delay on all top-to-bottom straight rays. Sampling more rays between those faces cannot resolve it. With 256 full-aperture rays, the posterior SD for the top–bottom mean difference is 98.4% of its prior SD. Both orthogonal contrasts retain 8.9% in the two-view design. A correlated prior can indirectly reduce uncertainty in an unobserved direction.

![Map RMSE and uncertainty of lateral and depth contrasts](results/tomography_geometry.png)

## Forward model

[Tomography code](tomography.py) traces segments through a 32 × 32 grid of 1 mm pixels. A vertical ray on a boundary averages adjacent cells. A row of A holds path lengths in mm. Multiplying by the slowness perturbation in µs/m gives residual travel time in ns. Timing errors have independent 10 ns SD. The Gaussian prior has zero mean perturbation, 10 µs/m SD and exponential spatial covariance with 2.5 mm length scale.

The posterior uses the full covariance and a Cholesky solve in measurement space. We invert posterior mean slowness for a speed estimate and reverse quantile order on inversion. An independent precision-matrix test checks the gain and covariance. The experiments assume known noise, exact geometry and a matched forward model without refraction, diffraction or reflectivity.

## Reproduce

Tested with Python 3.12.16 on CPU. Create a fresh environment and run the following from the repository root. The full experiment uses NumPy, SciPy and Matplotlib. The initial `reference.py` example uses the standard library alone.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python reference.py
python tomography.py
python figures.py
```

Compile [the research note](docs/main.tex) from `docs/` with pdfLaTeX after generating the figures. Re-running the scripts replaces generated files in `results/`. Floating-point and rendering differences are possible across systems.

[Seven geometries](results/metrics.csv) include sparse transmit and sparse receive. [Settings](results/settings.json) and [maps](results/maps.json) record the simulation parameters and figure data. Seed offsets 0, 1 and 2 give fields, primary noise and repeated phantom noise. Designs of equal size reuse the same noise draws.

## Original two-cell check

The unknowns are slowness perturbations in s/m. A row of the design matrix contains path lengths in metres, so the observation is a residual travel time in seconds. Independent prior standard deviations are 10 microseconds/m and independent timing errors have standard deviation 10 ns. The posterior standard deviation of the difference between cells is 14.1421 microseconds/m initially and after a (10, 10) mm path. Adding a (15, 5) mm path reduces it to 2.7702 microseconds/m. Repeating the symmetric path cannot resolve the difference. This check is linear and Gaussian, with prescribed paths and no reflectivity.

## Next experiment in reflection

1. Check one [NV-Raw2Insights-US simulation](https://huggingface.co/datasets/nvidia/NV-Raw2Insights-US) for axis order, geometry, time zero, demodulation phase and physical coordinate units. Keep the validation partition untouched during model selection.
2. Validate timing and phase on simple phantoms before fitting spatial maps. Perturb reflectivity at fixed sound speed and then reverse the test. Compare uniform speed and regularized inversion with posterior estimates.
3. At equal measurement counts compare sparse transmit, sparse receive and distributed masks. Split by phantom. Withhold reciprocal channel pairs together and prevent full-aperture inputs from leaking into masked inference.
4. Report map RMSE (m/s), marginal interval coverage and width, held-out complex residuals and focus change. The [Siemens subset](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/siemens-healthineers) can support transfer checks without quantitative in-vivo coverage claims.

No recordings are bundled. Keep local measurements and generated outputs outside version control.
