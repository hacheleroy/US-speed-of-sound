# Do more firings resolve local sound speed?

This CPU study separates local contrast recovery, predictive calibration and adaptive sensing. The [earlier study](../nvraw/README.md) keeps its original split and scores. The new cohort consists of 16 training simulations, 12 former pilot-test cases used for calibration and 12 previously unused validation simulations for testing. The 12 new IDs were sampled without replacement with NumPy seed 20261225 from the 69 unused official validation files. All 40 complete files have verified SHA-256 digests and distinct target fields. See the [manifest](manifest.json).

## P0 · Focused reflection matrix

[Time-domain focusing](focus.cpp) takes all 180 × 180 traces, each with 1,024 complex samples. Each 32 × 32 node uses five lateral input/output separations from −0.6 to 0.6 mm at a common midpoint. The earliest depth is clamped to 0.1 mm. At 1,540 m/s we interpolate IQ at the sum of the two propagation times, restore the carrier phase at 6.5 MHz and coherently average receivers. Contributions are stored separately per transmitter so a mask can be applied before summing. The resulting band samples the focused matrix and omits more distant offsets. Against an independent array calculation at four nodes per file, the largest relative L2 error is 0.000084. Median relative discrepancy between reversed offsets is 8.9%, a separate reciprocity diagnostic.

![First held-out simulation 0003. The left panel shows depth and offset, the other panels share a fixed colour range.](../results/aperture/fields.png)

## P1 · Representations

Each network predicts a centred field. We subtract each map's own mean and pool squared errors over maps and pixels before taking the square root. Each 24-input CNN uses 40 epochs, batches of eight and the mean of three fits with seeds 117–119. Channels are zero padded where needed. The preprocessing and number of firings differ for the legacy control. These scores compare pipelines. Only the dedicated mask experiments isolate changes in firing count.

| Input | Tx | Centred RMSE (m/s) | RMS contrast (m/s) |
|---|---:|---:|---:|
| Uniform map | 0 | 10.64 | 0 |
| Mean of centred training maps | 0 | 10.965 | 4.73 |
| Local IQ filters | 180 | 10.48 | 4.65 |
| Phase and autofocus features | 30 | 12.43 | 6.86 |
| Focused band | 180 | 10.85 | 4.00 |
| Distortion representation | 180 | 11.12 | 5.05 |

The reference contrast is 10.64 m/s. IQ filters improve on the training template in nine cases. Their paired RMSE difference is −0.48 m/s (95% interval −1.08 to +0.16, 5,000 resamples of 12 phantoms). The interval reflects test-case variation only.

- The [IQ branch](blocks.cpp) learns six shared complex filters on patches of four adjacent receivers and two samples. For each of four offset bands and each geometric cell, the quadratic form wᴴ E[vvᴴ] w exactly pools the filter power. Pooling loses phase between transmitters. The [reference phase pipeline](../nvraw/inverse.py) uses the original 30 firings.
- The focused branch uses log amplitude, real and imaginary parts of the normalized coherent sum and its magnitude at each separation. The [distortion branch](study.py) removes the homogeneous transmit propagation phase at the central focus and retains six complex subaperture averages and their amplitude features. This is a reduced element-to-focus representation.
- [Frequency scores](../results/aperture/representations.json) use a unitary 2-D FFT. Radial bands are in cycles per field of view. Their squared contributions add to the centred mean squared error. The IQ result in the highest band is 3.68 m/s against 3.67 for the flat control.

## P2 · Controls

![Errors by representation, spatial frequency and transmit count](../results/aperture/controls.png)

Retraining on the diagonal alone gives 10.55 m/s. Applying a random phase per transmit to the focused contributions gives 10.43. Cyclically shifting predictions across cases gives 10.81. The last two interventions freeze the full-band model. These controls give no evidence that the extra phases help this estimator. A fixed network trained at 180 emissions reaches 12.66 with six evenly spaced emissions. [All controls](../results/aperture/controls.json).

## P3 · Conditional sampling

The [mask study](generate.py) starts afresh. Three common transmit pairs supply a bulk estimate from a common-midpoint phase sweep. They are charged to every mask. Training draws from 30 designs across six budgets, including random and spread masks. The model sees focused features, local mask density, aperture spread, count and the bulk estimate. The six mandatory firings limit generalization to arbitrary masks. All receivers are used.

A CNN, a conditional velocity model and an epsilon predictor learn speed residuals. The two generators use training-set spectral whitening, 60 epochs, a cosine path, 16 integration steps and 32 samples per case. Flow uses angular rotation updates. Diffusion uses a deterministic DDIM update with a clipped clean estimate. Each model has one training seed. We calibrate a symmetric mean ± scaled standard deviation interval separately per generator and budget using the pooled 90th percentile of standardized absolute errors on the 12 calibration maps.

At 180 emissions the CNN, flow and diffusion mean reach 13.69, 17.13 and 18.75 m/s absolute RMSE. The flow and diffusion intervals cover 75.4% and 76.0% of test pixels, with mean widths 38.7 and 53.4 m/s. The worst flow case covers 35.0%. These are empirical conditional distributions with marginal pixel summaries, without a simultaneous coverage guarantee. [Case scores and CRPS](../results/aperture/generative.json).

## P4 · One prospective choice in replay

![Absolute error, calibration and paired differences for one simulated adaptive choice](../results/aperture/policies.png)

Using only the six initial observations, the [policy](active.py) projects flow samples onto vertical two-way delays down to approximately 26 mm. A greedy Gaussian variance update with assumed independent 25 ns noise selects six more elements. The delay model approximates information gain and does not model actual echo likelihoods. Compare with six spread additions and eight random draws, using the same sample noise across policies. The 12-shot spread calibration is held fixed.

| Policy | Absolute RMSE | Centred RMSE | 90% coverage |
|---|---:|---:|---:|
| Spread | 17.56 | 10.74 | 73.2% |
| Random, mean of eight | 17.39 | 10.81 | 74.2% |
| Active | 17.31 | 10.80 | 74.3% |

Errors are in m/s. The active minus spread local error is +0.052 m/s (95% interval −0.086 to +0.175). Against random it is −0.010 (−0.122 to +0.084), averaging random squared errors per case before resampling. Neither comparison establishes a benefit. [Selections and all policies](../results/aperture/active.json).

## Reproduce

From the repository root, use Python 3.12, g++ with OpenMP and a fresh cache with 13 GB free. The first command installs the CPU build. Use a separate directory from the partial-file benchmark.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-nvraw.txt
bash aperture/run.sh ../complete-cache
python -m unittest test_aperture
```

NVIDIA Corporation, [NV-Raw2Insights-US](https://huggingface.co/datasets/nvidia/NV-Raw2Insights-US), [Open-H-RF conversion](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/385b5b783dbbbff87dcc12c7af7a025ae39b5cd1/nv-raw2insights-us), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figures use centred reference maps, focused signals and fitted predictions from k-Wave simulations. No raw channels are redistributed. The historical Delft study uses measured transmission data.
