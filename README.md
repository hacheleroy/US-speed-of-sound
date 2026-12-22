# Speed-of-sound inference from sparse ultrasound channels

Which parts of a sound-speed map can a transmit/receive mask resolve when reflectivity is unknown?

**22 December 2026 · Analytic reference only.** The current code checks posterior uncertainty in a two-cell travel-time model. A channel-domain forward model, reflectivity inference and experimental reconstruction remain open.

## Reproduce the check

From the repository root with Python 3.10+ and no external dependencies, run

```sh
python reference.py
python -m unittest -v
```

The unknowns are slowness perturbations in s/m. A row of the design matrix contains path lengths in metres, so the observation is a residual travel time in seconds. Independent prior standard deviations are 10 microseconds/m and independent timing errors have standard deviation 10 ns. The posterior standard deviation of the difference between cells is 14.1421 microseconds/m initially and after a (10, 10) mm path. Adding a (15, 5) mm path reduces it to 2.7702 microseconds/m. Repeating the symmetric path cannot resolve the difference. This check is linear and Gaussian, with prescribed paths and no reflectivity.

## First experiment to design

1. Check one [NV-Raw2Insights-US simulation](https://huggingface.co/datasets/nvidia/NV-Raw2Insights-US) for axis order, geometry, time zero, demodulation phase and physical coordinate units. Keep the validation partition untouched during model selection.
2. Validate timing and phase on simple phantoms before fitting spatial maps. Perturb reflectivity at fixed sound speed and then reverse the test. Compare uniform speed and regularized inversion with posterior estimates.
3. At equal measurement counts compare sparse transmit, sparse receive and distributed masks. Split by phantom. Withhold reciprocal channel pairs together and prevent full-aperture inputs from leaking into masked inference.
4. Report map RMSE (m/s), marginal interval coverage and width, held-out complex residuals and focus change. The [Siemens subset](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/siemens-healthineers) can support transfer checks without quantitative in-vivo coverage claims.

No recordings are bundled. Keep local measurements and generated outputs outside version control.
