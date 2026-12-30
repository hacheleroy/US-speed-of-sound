# Mapping the speed of sound with ultrasound

An ultrasound pulse travels faster through some materials than others. By measuring how long pulses take to cross an object along different paths, we can build a map of the local speed of sound.

[Transmission](#what-a-second-view-reveals) · [Single-probe pulse-echo](#what-can-a-single-probe-measure)

**Is it better to take more measurements from one side or add a second view?** In this simulation, two views at right angles reduced the average map error by **22.1%** at the same measurement count.

[Sampling benchmark](#how-does-sampling-scale-to-16-hidden-contrasts) · [Run the short demo](demo.ipynb)

## Can a direct posterior stay calibrated across instrument changes?

**With shared electronics, RF inversion gives the lowest local RMSE and the calibrated direct model gives the lowest CRPS. When channel responses and noise change between acquisitions, direct prediction is more robust.** The calibration penalty gives only a small benefit on matched pairs. Raw coverage stays below 90%.

![Local change RMSE, CRPS and coverage on earlier media, fresh pairs and a paired instrument shift](results/continuous/direct_change.png)

| Model | Fresh RMSE | Fresh CRPS | Raw 90% coverage | Width | Shift RMSE | Shift CRPS | Shift coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF Geometry | 24.90 | 13.64 | 32/48 | 46.96 | 40.80 | 26.19 | 33/48 |
| RF Full | 26.60 | 14.71 | 30/48 | 46.91 | 43.90 | 29.75 | 26/48 |
| Direct | 26.88 | 13.32 | 36/48 | 84.31 | 31.50 | 17.61 | 39/48 |
| Direct + calibration | 26.68 | 13.13 | 37/48 | 86.22 | 31.83 | 17.76 | 40/48 |

**Data.** Add 48 full-wave simulations for 24 fresh media (IDs 312–335), each with two reflectivity contrasts. Hold out the 16 mm radius probe and use six off-grid change positions. Fresh shares channel gains, delays and standardized noise within each pair. Shift reuses the same media and redraws channel response and noise for the second acquisition. The global delay and nominal SNR stay fixed. All speed labels are simulated.

**Direct distribution.** Condition on the delay-averaged whitened RF difference, orthogonal energy and alignment with each spatial response. A shared network scores a joint grid of 21 positions and 41 signed peak changes with the same fixed shape as the RF inversions. Reversing the pair reverses the amplitude axis. Training on 112 media minimizes cross-entropy against smoothed location and amplitude labels. The calibrated variant adds ten times the mean squared deviation from uniformity at nine probability levels of a smoothed probability integral transform, using both signs of the local projection. This is a marginal calibration objective. It cannot guarantee conditional coverage. Both direct variants use physics-derived features.

**Scores.** RMSE, CRPS and interval width are in m/s for the projection on the true local template, used for training and evaluation only. Direct calibration raises fresh coverage by one contrast and increases width by 1.91 m/s. Under shift the plain direct variant is slightly better on both error scores. Separate expansion on 16 linear-array calibration backgrounds adds 4.01 m/s per side for the calibrated direct model, covering both contrasts in 20/24 fresh media versus 17/24 before expansion. The shifted mean width before expansion reaches 125.05 m/s.

[Weights, training diagnostics, intervals, peak and local errors](results/continuous/direct_change.json). Reuse the earlier full-wave caches.

```bash
python -m unittest test_direct_change
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python direct_change.py support_cache
```

## Does local covariance improve paired speed estimates on new media?

**On 24 new simulated media, geometry alone gives 29.50 m/s RMSE, close to the pooled covariance at 29.59 m/s. Adding depth and amplitude raises RMSE to 30.72 m/s despite slightly better conditional RF likelihood.** All three new laws cover only 29 of 48 contrasts with nominal 90% intervals.

![Local speed errors, distribution scores and raw interval coverage on two held-out sets](results/continuous/multivariate_rf.png)

| Model | Earlier RMSE | New RMSE | New CRPS | New mean width | Both contrasts covered | RF loss |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 31.84 | 33.68 | 19.06 | 55.91 | 15/24 | — |
| Pooled | 25.39 | 29.59 | 16.26 | 50.39 | 12/24 | 1.19224 |
| Geometry | 25.31 | 29.50 | 16.20 | 50.30 | 12/24 | 1.18903 |
| Full | 26.23 | 30.72 | 17.24 | 48.60 | 11/24 | 1.18875 |

**Split.** Add 176 full-wave solves in 88 pairs, including 64 new training and 24 held-out two-inclusion backgrounds. Fit on 112 media across four familiar arrays. Reserve 16 linear-array media for calibration. Retain the 12 earlier test backgrounds. Both test sets use the held-out 16 mm radius array, six off-grid change locations and two reflectivity contrasts per medium. The electronics and standardized noise are matched within each pair. The new media are independent realizations in the same simulator family.

**Error law.** Fit a shared gain and predict scale from residual energy orthogonal to the 16 whitened response modes. Model the remaining multivariate Gaussian discrepancy by kernel-weighted residual outer products with 50% shrinkage toward an isotropic matrix of equal trace. Pooled uses equal weights. Geometry uses pitch and curvature. Full also uses candidate depth and absolute amplitude. This residual includes measurement and basis errors. The last column is a separate diagnostic in nats per real mode evaluated at known physical parameters.

**Inversion.** Marginalize 21 shared delays and infer a fixed-shape change over 7 lateral positions, 3 depths and 41 signed amplitudes from −100 to 100 m/s. Condition on orthogonal energy as in the previous approximation. Use true local templates only for scoring. RMSE, CRPS and width are in m/s. Previous uses a continuous prior and fewer training media, so isolate covariance effects by comparing the other three rows.

**Calibration.** Use the largest worst-contrast miss across 16 calibration media. This adds 38.74 m/s on each side for Full, covering both contrasts in 22/24 media at mean width 126.07 m/s. Geometry reaches 23/24 at width 137.42 m/s. The geometry shift limits any coverage guarantee.

[Per-contrast intervals, calibration, conditional scores and ground truth](results/continuous/multivariate_rf.json). Reuse the full-wave caches below.

```bash
python -m unittest test_multivariate_rf
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python multivariate_rf.py support_cache
```

## Can observed RF residuals predict local speed uncertainty?

**Conditional error modelling improves local RMSE for the matched 60 m/s perturbation from 40.53 to 27.88 m/s. On 12 new backgrounds with variable amplitudes, RMSE rises from 29.49 to 31.84 m/s.** Raw intervals still under-cover. A separate calibration step achieves coverage on this sample by substantially increasing width.

![Excluded curved array. CRPS and widths use m/s. The dashed line marks 90% marginal coverage before expansion.](results/continuous/conditional_error.png)

| Excluded array | Product RMSE | Constant RMSE | Conditional RMSE | Conditional 90% coverage | Width before → after |
|---|---:|---:|---:|---:|---:|
| Variable amplitude | 29.49 | 30.62 | 31.84 | 16/24 | 63.1 → 142.0 |
| Matched, 60 m/s | 40.53 | 33.29 | 27.88 | 6/12 | 69.2 → 148.1 |
| Fresh noise, 60 m/s | 39.50 | 33.91 | 33.42 | 6/12 | 77.5 → 156.4 |
| Fresh noise, 30 m/s | 20.21 | 20.04 | 15.84 | 11/12 | 69.7 → 148.7 |

**Data.** Add 152 full-wave simulations in 76 pairs. Draw peak changes uniformly from 8 to 95 m/s. Use 48 distinct training backgrounds across the four familiar arrays, 16 linear-array calibration backgrounds and 12 held-out curved-array backgrounds at six unseen locations. Each supplies two reflectivity contrasts. The matched, fresh and half-amplitude checks reuse the benchmark below. All speed labels are simulated.

**Conditional likelihood.** At each candidate delay, whiten the paired RF difference and decompose it along and orthogonal to the 16-mode response. In the response subspace, fit a gain (.884) and a Gaussian discrepancy with a shrunk covariance. Learn its log variance from log mean squared orthogonal energy (slope .876). Constant uses a fixed variance. Both share the same background model and change prior. Multiply the conditional likelihood by midpoint evidence to weight 21 delays. Treating orthogonal energy as given drops its density in the delay weights, an approximation. The fit absorbs propagation, measurement and basis errors. No perturbation template enters test inference.

**Uncertainty.** Score 4,096 change draws per pair against the true local template. On variable amplitudes the conditional CRPS is 18.86 versus 17.25 for the mixture product. On matched pairs it improves from 23.63 to 17.77. Calibrate on the worse interval miss across contrasts of each of 16 separate linear-array backgrounds. The 90% finite-sample quantile here is the maximum. Conditional expands each side by 39.46 m/s. Joint coverage on variable amplitudes rises from 7/12 to 12/12 backgrounds. Expanded intervals also cover all six matched backgrounds, but their average width exceeds twice the change. Transfer and sharp calibration remain open.

[Fit, calibration, per-contrast truth, scores and intervals](results/continuous/conditional_error.json). Reuse the full-wave caches below.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_conditional_error
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python conditional_error.py support_cache
```

## What should two acquisitions share?

**On a curved probe excluded from training, the joint model with a shared background and delay lowers local RMSE from 40.53 to 37.26 m/s. Its intervals cover only 4 of 12 contrasts. Adding the fitted residual correlation reduces coverage to 2 of 12 and raises RMSE to 49.82 m/s.**

![Local scores on the excluded array for matched noise, a fresh noise realization and smaller perturbations with fresh noise. The dashed line marks 90% of 12.](results/continuous/paired_posterior.png)

| Matched test, +60 m/s | RMSE | CRPS | 90% width | Contrasts covered | Both on same background |
|---|---:|---:|---:|---:|---:|
| Product of mixture posteriors | 40.53 | 23.63 | 75.87 | 9/12 | 3/6 |
| Independent Gaussian maps | 48.15 | 29.22 | 80.92 | 7/12 | 1/6 |
| Gaussian maps, one delay | 49.71 | 29.64 | 76.28 | 8/12 | 2/6 |
| Common background and delay | 37.26 | 25.24 | 58.85 | 4/12 | 1/6 |
| Shared residuals as well | 49.82 | 33.99 | 32.44 | 2/12 | 0/6 |

**Joint likelihood.** Represent the two standardized maps by a midpoint and a change. With the geometry-conditioned RF operator B below, the average RF measures the midpoint and the difference measures the change. Given one delay, these two Gaussian likelihoods have respective noise covariances (1+ρ) C / 2 and 2(1−ρ) C. Multiply their evidences before sampling one of 21 delays. Draw midpoint and change at that same delay and reconstruct both maps. The independent Gaussian control with tied delay uses midpoint covariance I/2 and change covariance 2I. Common and Shared use I for the midpoint and the second moment of eight training change templates with 20% isotropic shrinkage for the change. Shared estimates ρ = .812 from whitened residuals on four training arrays. This scalar approximates common clutter and instrument effects. It can overstate how precisely the difference is modelled.

**Checks.** All scores except counts are in m/s. Project 4,096 sampled map differences onto the test template only for evaluation. Product repeats the previous h=.5 inference with the same RF inputs. The script checks its interval bounds and CRPS against the previous implementation. Here RMSE uses Monte Carlo means. On 32 separate linear-array calibration backgrounds, the per-side expansions for Product, Common and Shared are 68.16, 45.94 and 80.13 m/s. On the excluded array the expanded intervals cover both contrasts on 6, 6 and 5 of 6 backgrounds respectively.

**Stress tests.** Preserve channel responses and timing while replacing the second noise realization. The Shared CRPS rises to 35.38 versus 23.55 for Product. Twelve extra full-wave simulations on six other backgrounds at +30 m/s and fresh noise give 20.84 versus 11.30. This changes amplitude and background together. All speed labels in this experiment are simulated. The small number of independent backgrounds limits calibration claims.

[All arrays, draws summarized by interval, training covariance and calibration](results/continuous/paired_posterior.json). Reuse the full-wave caches below.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_paired_posterior
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paired_posterior.py support_cache
```

## Can RF-conditioned speed maps resolve a local perturbation?

**Global error improves slightly on the held-out curved array, but local intervals remain too narrow.** At bandwidth .5 the nominal 90% interval contains the true +60 m/s change in 9 of 12 contrasts and in both contrasts on 3 of 6 backgrounds. Calibration on a linear array covers all six backgrounds at the cost of nearly tripling mean interval width.

![Map RMSE, joint coverage before and after calibration, and marginal-product intervals on the excluded array. Dots show posterior means and the dashed line is the true change.](results/continuous/map_posterior.png)

| Prior bandwidth | Unseen RMSE (m/s) | Masked NLL | Local CRPS (m/s) | Both covered | Width before → after (m/s) |
|---|---:|---:|---:|---:|---:|
| 1 (Gaussian) | 15.18 | 1.2732 | 29.22 | 1/6 | 80.9 → 226.5 |
| .8 | 15.08 | 1.2732 | 28.32 | 1/6 | 80.2 → 221.5 |
| .5 | 15.01 | 1.2764 | 23.62 | 3/6 | 75.9 → 212.2 |

**Generative model.** Encode 64 training maps in the 16 standardized speed modes of the geometry-conditioned forward benchmark below. Give each code z an equally weighted Gaussian component with center √(1−h²) z and covariance h² I. This preserves the first two moments. Condition each component on the observed RF channels using the learned full-wave linear likelihood and shared residual covariance. Marginalize the 21 common delays and all components by their evidence. Draw a component and delay jointly, sample the conditional Gaussian and decode linearly to a 25×65 map. The model enforces consistency through a surrogate likelihood and cannot represent variations outside its basis. Hidden channels enter only the predictive score in nats per complex value.

**Test.** On 64 other maps with two contrasts per array, the .5 minus Gaussian RMSE difference is −.17 m/s (95% paired bootstrap −.42 to +.09, mean contrasts first, 10,000 resamples, NumPy seed 75). On three Stanford phantoms (Ali et al., Open-H-RF, CC BY 4.0) masked NLL changes from 2.544 to 2.541. These are experimental RF checks without local speed labels.

**Intervals.** Use the six paired test backgrounds from the local sensitivity study below. Project the difference of 4,096 independent draws from each sign onto the known unit-peak perturbation template for scoring only. The product of marginal posteriors ignores shared nuisance correlations. Report central 90% intervals and the empirical continuous ranked probability score. Calibrate separately for each h on 32 additional linear-array backgrounds (indices 64–95, 64 new full-wave simulations), reusing the six template locations. Expand each end by the 30th smallest of 32 distances from truth to interval, taking the worse contrast per background. At h=.5 this adds 68.15 m/s per side. The two-contrast criterion is stricter than marginal coverage. Neither transfer between arrays nor coverage at other perturbation amplitudes is guaranteed.

[Per-map errors, masked scores and local rows in lower, mean, upper, CRPS order](results/continuous/map_posterior.json). Reuse the full-wave and Stanford caches below.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_map_posterior
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python map_posterior.py support_cache
```

## Does preserving local sensitivity improve speed inversion?

**On a curved array excluded from fitting, the sensitivity objective improves prediction of the RF change in all six paired media. The joint model without that penalty recovers the local speed change more accurately.** Global speed RMSE on this array falls from 15.18 to 15.00 m/s with the penalty, with appreciable uncertainty.

![Global map error and normalized squared errors for matched RF and speed differences. Dashed lines indicate predicting no change.](results/continuous/joint_array.png)

| Training and evaluation | Map RMSE (m/s) | RF difference NMSE | Speed difference NMSE |
|---|---:|---:|---:|
| Forward, familiar | 14.42 | .670 | .614 |
| Joint, familiar | 15.43 | .716 | .472 |
| Sensitive, familiar | 14.87 | .587 | .457 |
| Forward, unseen | 15.18 | .689 | 1.007 |
| Joint, unseen | 15.37 | .703 | .686 |
| Sensitive, unseen | 15.00 | .634 | .859 |

**Matched perturbations.** Run 124 extra full-wave simulations with local Gaussian speed changes of opposite signs (±30 m/s peak, .68 and .43 mm standard deviations). For training, use eight locations on eight backgrounds per familiar array. For testing, use six other locations on six backgrounds from the held-out map set on all five arrays. Backgrounds, reflectivity, delays, channel responses and standardized noise draws match within each pair. Noise amplitude follows signal power. Each simulation supplies two contrasts. Evaluate the difference between the two reconstructions against the known map difference. An NMSE of one corresponds to predicting no change.

**Training.** Start with the four geometry-dependent operators below and retain their mean offsets, 16-mode speed basis and shared covariance. Update the RF sensitivities through the exact Gaussian inverse at the known training delay. Joint minimizes normalized RF and map losses plus .15 times relative squared parameter change. Sensitive adds .5 times the sum of normalized RF and speed difference losses. Use 90 Adam steps. At inference integrate the unknown common delay over the original 21-point grid. Tests check the inverse gradient and reproduce all Forward baseline errors.

**Transfer.** On the unseen array, Sensitive minus Forward map RMSE is −.18 m/s (95% paired bootstrap −.68 to +.34). Average both contrasts before resampling the 64 test maps 10,000 times with NumPy seed 74. Relative to Joint, Sensitive recovers the local speed change better on just two of six unseen backgrounds. Across the four familiar arrays it improves local recovery but loses global accuracy relative to Forward. The three Stanford phantoms at .2 mm pitch give masked scores of 2.544, 2.555 and 2.550 nats per hidden complex value respectively. These RF scores cannot validate experimental speed sensitivity.

[Training histories, per-map and paired responses, masked scores](results/continuous/joint_array.json). Reuse the full-wave and Stanford caches below (Ali et al., Open-H-RF, CC BY 4.0). The additional paired simulations are cached separately.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_joint_array
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python joint_array.py support_cache
```

## Can a forward model use the probe geometry?

**On 64 new full-wave media, geometry conditioning reduces speed RMSE relative to pooled training on all four familiar arrays. On an unseen curved array it improves RF prediction but increases speed RMSE from 14.84 to 15.18 m/s.** The effect of geometry depends on the array excluded from training.

![Forward prediction and speed errors on five arrays, four leave-one-array-out comparisons and the Stanford masked RF test](results/continuous/array_forward.png)

| Array | Frozen linear | Pooled | Conditioned | Excluded, pooled | Excluded, conditioned |
|---|---:|---:|---:|---:|---:|
| Linear, 1 mm | 14.29 | 14.58 | 14.40 | 17.28 | 17.62 |
| Narrow, .75 mm | 17.33 | 15.86 | 14.60 | 17.76 | 16.80 |
| Wide, 1.25 mm | 18.99 | 14.16 | 14.00 | 16.27 | 17.22 |
| Convex, radius 12 mm | 21.81 | 14.92 | 14.68 | 16.58 | 16.24 |
| Unseen, radius 16 mm | 15.42 | 14.84 | 15.18 | — | — |

**Design.** Use 64 common training maps (0–63), two contrasts and three random instrument draws on each of four layouts. Recompute wave fields and arrival gates at the actual mesh locations. Test on maps 160–223, both contrasts, with matched instrument perturbations. The two curved probes have projected pitches 1.25 and 1 mm respectively. The 16 mm radius array supplies no training data.

**Learning.** Regress aligned complex RF on 16 speed modes for each training layout. Interpolate the intercept and sensitivity matrix by Gaussian kernel ridge regression with penalty .10 on deviations from the layout average. The kernel uses receive pitch and transmit and receive sag in units of .25, .5 and .5 mm. All controls share pooled residual covariance with 60% isotropic shrinkage and integrate the same delay grid. Frozen fixes only the mean operator at the linear layout. Distant supplies the farthest training geometry. Absolute scores differ from the 128-map experiment below.

**Transfer.** Entries are mean per-map RMSE in m/s. The last two columns refit the operator and covariance after removing each array. Conditioning helps the narrow and convex arrays and hurts the linear and wide ones. On the separate unseen array, normalized RF squared error with known speed and timing falls from .908 to .888. The paired change in reconstructed speed error is +.35 m/s (95% bootstrap −.11 to +.81). Average contrasts first and resample 64 maps 10,000 times with NumPy seed 73. On the familiar narrow array the change is −1.26 m/s (−1.90 to −.64).

**Stanford check.** Reuse the three phantoms below. Approximate relative pitch by scaling with the fivefold frequency ratio. At .2 mm the conditioned masked score is 2.544 versus 2.532 nats per hidden complex value for pooling. At .4 and .6 mm the kernel extrapolates toward pooling, giving nearly identical predictions. These virtual apertures come from one probe. The pitch approximation omits element directivity and relative array offsets. No experimental speed labels enter this comparison.

[Geometry weights, individual errors and masked scores](results/continuous/array_forward.json). Use g++, the previous full-wave cache and Stanford files (Ali et al., Open-H-RF, CC BY 4.0).

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_array_forward
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python array_forward.py support_cache
```

## Can RF observations select a covariance that transfers across probes?

**A fixed mixture beats the RF-conditioned mixture for speed reconstruction on all three simulated arrays. On Stanford phantom RF, shuffling the adaptive weights across tiles preserves the apparent improvement.** The most reliable gain comes from covariance regularization.

![Mean map RMSE by reflectivity contrast and simulated geometry, then masked RF scores at three effective pitches](results/continuous/adaptive_rf.png)

| Covariance policy | Linear | Narrow | Convex | Masked Stanford NLL |
|---|---:|---:|---:|---:|
| Source | 15.44 | 19.85 | 22.21 | 13.8995 |
| 60% isotropic shrinkage | 13.32 | 16.29 | 18.87 | 2.4791 |
| Fixed mixture | 13.33 | 16.26 | 18.96 | 2.3221 |
| Shuffled weights | 13.64 | 16.71 | 19.37 | 2.3190 |
| Adaptive mixture | 13.59 | 16.82 | 19.30 | 2.3191 |
| Hard selection | 14.07 | 16.94 | 19.49 | 2.4725 |

**Learning.** Fit a shared forward mean and seven residual covariance experts on 128 linear-array full-wave maps. Use the pooled law, two contrast-specific estimates shrunk 35% toward the pooled law, and 10%, 25%, 60% and 100% shrinkage toward an isotropic law. Apply shrinkage to the entire RF vector, including masked channels. This changes their conditional distribution compared with the observed-only update below.

A softmax gate uses only observed RF spectral power, dispersion, frequency coherence and spatial coherence. On 32 separate maps with two contrasts and six instrument draws, minimize map mean squared error plus 0.25 times the squared coefficient norm. Compare with an intercept-only fit, a hard choice of one covariance, and 100 permutations of the gate within each test set. Soft prediction mixes conditional distributions, including between-component uncertainty. Score the joint masked block by log-sum-exp over experts after integrating timing. No test-time fitting.

**Frozen geometry transfer.** Re-simulate the same 64 unseen maps at both contrasts with matched instrument perturbations. Change the 1 mm receive pitch to 0.75 mm on a narrow array or 1.25 mm projected onto a convex arc of radius 12 mm. Move transmitters as well, round positions to the 0.125 mm mesh and adjust the direct-arrival gate. The inference model keeps its original geometry. Mean paired map RMSE increases for adaptive versus fixed by .26, .56 and .34 m/s (95% paired bootstrap intervals [.04, .51], [.26, .85] and [.10, .60]). Average contrasts first, then resample maps 10,000 times with NumPy seed 72.

**Measured RF.** Extract 24 tiles per Stanford phantom (SATS, S4, S5) at each effective pitch of .2, .4 and .6 mm. These virtual apertures subsample the same L12-3v probe. Adaptive scores are 2.3017, 2.3504 and 2.3053 nats per hidden complex value. Shuffling yields 2.3015, 2.3503 and 2.3051. The isotropic expert alone averages 2.3113 but reconstructs simulated speeds less accurately than the fixed mixture. There is no independent experimental speed label or second physical probe in this comparison.

[Gate parameters, individual weights, map and tile scores](results/continuous/adaptive_rf.json). Reuse the full-wave and Stanford caches below (Ali et al., Open-H-RF, CC BY 4.0).

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_adaptive_rf
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python adaptive_rf.py support_cache
```

## Can a learned covariance protect speed estimates across media?

**The cross-fitted precision reduces mean simulated map RMSE from 15.44 to 13.64 m/s. Simple 25% isotropic shrinkage reaches 13.80 m/s and predicts missing Stanford RF best.** The efficiency objective favors different models when evaluated on familiar and unfamiliar covariance structures.

![Minimum mean efficiency in three groups, simulation RMSE by map type and masked RF likelihood on Stanford phantoms](results/continuous/robust_precision.png)

| Precision | Worst simulated test efficiency ↑ | Worst RF proxy ↑ | Map RMSE (m/s) ↓ | Stanford NLL ↓ |
|---|---:|---:|---:|---:|
| Source | 25.76% | 28.97% | 15.44 | 13.80 |
| White25 | 26.35% | **41.19%** | 13.80 | **13.09** |
| Equal mix | 27.63% | 34.76% | 14.27 | 13.46 |
| Robust | 26.61% | 31.59% | 13.93 | 13.48 |
| Cross-fit | **28.18%** | 38.52% | **13.64** | 13.32 |

**Learning.** Keep the forward map from 128 full-wave training media fixed. Mix four inverse covariances with nonnegative weights summing to one. The candidates invert the source, 25% isotropic shrinkage, 50% shrinkage toward independent traces, and a 50% blend with residual covariance on 32 calibration maps. Match trace after inversion. Using the local score comparison below, maximize the minimum across environments of the average of 16 efficiency eigenvalues after eliminating 11 timing parameters. Precompute score sensitivities and all cross-covariances. Solve the constrained problem from the simplex center and vertices.

**Overfitting check.** The first fit reaches 73.38% worst mean efficiency on the four fitting laws. A secondary fit splits the 32 calibration maps into halves, builds the fourth candidate from one half and evaluates on the other, then reverses the halves. Keep both contrasts and all draws for each map together. Rebuild that candidate with all 32 maps after fitting. The resulting precision weights are .157, .163, .608 and .073 (rounded). Neither optimization uses test or experimental data.

**Evaluation.** The simulated test laws use 50% isotropic replacement and separate blends with residuals from unseen single and double inclusions. The three RF proxies mix source covariance equally with trace-matched covariance from 24 unlabeled tiles per Stanford phantom. These proxies include reflectivity and possible speed variation. The local efficiency calculation assumes optimal centering. Actual prediction uses the earlier common-delay mixture and preserves the conditional hidden RF law given observed RF and speed. NLL is in nats per hidden complex value. No independent experimental speed labels are available.

**Map errors.** On 64 test maps at two contrasts, cross-fitting improves 56/64 map averages against source. The mean paired RMSE difference is −1.81 m/s (95% bootstrap −2.28 to −1.35). Against White25 it is −.16 (−.44 to +.12). Average contrasts first and resample 64 maps 10,000 times with NumPy seed 71. The cross-fit variant was explored after the first fit on this benchmark.

[Weights, spectra, map and tile scores](results/continuous/robust_precision.json). Reuse the simulation and Stanford caches below (Ali et al., Open-H-RF, CC BY 4.0).

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_robust_precision
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python robust_precision.py support_cache
```

## Are timing signatures robust to covariance error?

**At 25% isotropic covariance replacement, the matched model retains 99.97% of its speed information after eliminating timing. The original score statistics reach only 65.39% efficiency under that same perturbation.** Stanford reciprocal measurements show a small native timing effect with no consistent predictive gain.

![Mean and worst information ratios, apparent differential delays by element and held-out reciprocal RF improvement](results/continuous/timing_robustness.png)

| Isotropic replacement | Matched retention | Original score efficiency | Worst efficiency |
|---|---:|---:|---:|
| 0% | 99.976% | 100% | 100% |
| 10% | 99.975% | 86.50% | 83.49% |
| 25% | 99.967% | 65.39% | 59.47% |
| 50% | 99.935% | 42.90% | 34.85% |
| 100% | 95.744% | 7.20% | .14% |

**Two denominators.** Mix the learned full-wave residual covariance with isotropic noise of equal trace and rotate the remaining structured part with the 11 timing coordinates. Compare efficient speed information to known timing within each perturbed law. Separately, retain the original linear and quadratic scores. Compute the derivative S of their expectations and covariance V under the perturbed Gaussian. Compare the timing Schur complement of Sᵀ V⁻¹ S to that of the perturbed Fisher matrix. This is a local, optimally centered score comparison. The replacement fraction is a stress parameter with no measured correspondence to the phantom data.

**Reciprocal RF.** On the first synthetic aperture of each Stanford phantom, compare 4,308 reciprocal pairs up to 24 pitches apart. Use four depth windows at 10–25 mm and 12 frequencies from 1.5 to 7 MHz. Under reciprocity the phase difference for pair i,j contains −2π f (dᵢ − dⱼ), with d the transmit minus receive delay. Fit zero-mean element offsets from weighted principal cross phases at alternating frequencies on two files. Test the six unused frequencies on the third file. Only differential delays are accessible. Phase wrapping and violations of reciprocity can bias the fit.

| Excluded file | Fitted delay SD (ns) | Delay-only RF error reduction | Within-file depth transfer | Injected delay RMSE (ns) |
|---|---:|---:|---:|---:|
| ATS | .874 | +.028% | −.279% | .265 |
| S4 | 1.203 | −.010% | −.122% | .275 |
| S5 | .941 | +.009% | −.170% | .298 |

**Checks.** Error is normalized squared reciprocal mismatch relative to zero correction. Constant phase and phase plus slope both worsen cross-file predictions on all three files. Within each file, exchange the 10/20 and 15/25 mm depth groups while holding out frequencies. Inject 20 synthetic 5 ns RMS element patterns into training cross spectra per fold and score the fitted change from the original solution. This positive control validates recovery of an added ramp. Neither native delay accuracy nor experimental speed is known.

[Information spectra, depth and frequency scores and fitted delays](results/continuous/timing_robustness.json). Reuse the Stanford and simulation caches below (Ali et al., Open-H-RF, CC BY 4.0).

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_timing_robustness
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python timing_robustness.py support_cache
```

## How much speed information survives uncertain channel timing?

**In the fitted Gaussian RF model the weakest speed direction retains 99.89% of its local information when timing rotates the covariance. Holding covariance fixed reduces this to 86.62%.** This difference makes the assumed covariance a key experimental uncertainty.

![Speed information by direction, change of joint Fisher matrix and held-out Stanford RF score](results/continuous/joint_fisher.png)

| Source model | Mean retained | Minimum retained |
|---|---:|---:|
| Common delay | 99.997% | 99.945% |
| Common and relative delays | 99.976% | 99.886% |
| Same with timing prior | 99.977% | 99.893% |
| Fixed covariance, no prior | 96.929% | 86.625% |
| Fixed covariance, Gaussian integral | 99.219% | 92.505% |

**Local experiment.** Reuse the forward density trained on 128 full-wave maps below. On 24 visible Tx–Rx pairs and 12 frequencies, differentiate the real-packed mean and covariance at mean speed coordinates and zero delay. Use 16 speed modes, one common delay, three zero-sum transmitter contrasts and seven receiver contrasts. Each channel rotates by −2π times frequency times summed delay. The Gaussian Fisher matrix includes half the Gram matrix of whitened covariance derivatives. Remove timing via the Schur complement and report generalized eigenvalues relative to known timing. The optional prior has standard deviations 200 ns common and 60 ns per orthonormal contrast. Residual covariance already contains simulated instrument variation. These are additional timing perturbations of the fitted law.

**Marginalization controls.** Schur elimination is local. For a linearized mean and fixed covariance, direct integration of Gaussian timing offsets reproduces the prior-augmented Schur result. Separately, sum the full likelihood over 21 equiprobable common delays from −0.5 to 0.5 µs. Subtract the expected conditional score variance from complete information using 2,048 simulated observations. Mean loss is .0092 percentage points (Monte Carlo SE .0039). This sum covers only the common delay.

**Adaptation.** Use two Stanford phantoms to fit a 90% target blend, scoring the third in turn. Match means and Cholesky factors with an invertible affine map after applying delays. Ordering observations before hidden entries prevents leakage. Transport the entire family, including covariance tangents. Maximum absolute deviation of joint generalized eigenvalues from one stays below 6e−15 across folds. Free adaptation reaches 9.26 and speed-only protection 9.55. For prediction, retain the previous common-delay mixture and include the hidden Jacobian. Mean NLL in nats per hidden complex value falls from 13.80 to 12.43 with joint transport. Free and speed-only fits reach 11.63 and 11.50. Preserving model information costs predictive accuracy here. Experimental speed remains unverified.

[Per-fold information matrices, spectra and tile likelihoods](results/continuous/joint_fisher.json). Reuse the Stanford and simulation caches below (Ali et al., Open-H-RF, CC BY 4.0).

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_joint_fisher
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python joint_fisher.py support_cache
```

## Can RF adaptation preserve speed information?

**At a fixed delay the learned speed statistic can be preserved exactly while adapting RF prediction.** On Stanford phantoms the average missing-channel NMSE drops from 1.810 to 1.018 at full adaptation. Unknown delay changes the result because the relative evidence for different delays can still move.

![Simulated speed error at known and unknown delay and held-out experimental RF prediction](results/continuous/protected_scores.png)

| Adaptation | Weight | Known-delay RMSE | Unknown-delay RMSE | Stanford NMSE | Stanford NLL |
|---|---:|---:|---:|---:|---:|
| Source | 0 | 15.58 | 15.44 | 1.810 | 13.80 |
| Free | .5 | 14.70 | 14.72 | 1.363 | 10.07 |
| Protected | .5 | 15.58 | 15.51 | 1.381 | 10.06 |
| Free | .9 | 13.40 | 13.62 | 1.085 | 11.63 |
| Protected | .9 | 15.58 | 15.41 | 1.108 | 11.50 |
| Free | 1 | 13.85 | 14.98 | .986 | 15.53 |
| Protected | 1 | 15.58 | 16.03 | 1.018 | 14.99 |
| Frozen observed law | 1 | 15.58 | 15.44 | 1.218 | 15.68 |

**Representation.** Learn the 16-mode forward map B and residual covariance C below. For observed entries o, form W by solving Coo W = Boᵀ and padding the hidden rows with zeros. At a fixed delay, centered RF times W and the Fisher matrix Bo Wo determine all Gaussian log likelihood ratios for speed. Use the residual projection P = I − W(WᵀCW)⁻¹WᵀC. Project the experimental mean update on the right by P and the covariance update by Pᵀ and P. Because PW = 0, the statistic and Fisher matrix are unchanged. The relative matrix discrepancy stays below 1e−8. This guarantee concerns the learned likelihood.

**Delay control.** The 21 delay weights still respond to nuisance variation. In a separate control, freeze the observed likelihood completely and adapt only the conditional law of hidden channels given observations, delay and speed. This preserves even the delay mixture. Unconstrained adaptation at .9 gives the lowest simulated mean error in this sweep. Preserving information in a misspecified model need not improve reconstruction.

**Scope.** RMSE in m/s reuses the 64 simulated test maps at two contrasts, averaged over three adaptation fits. Each fit uses unlabeled tiles from two Stanford phantoms and scores the third. NLL is in nats per hidden complex entry. Lower experimental RF error does not validate local speed on the phantoms.

[All fold-level scores and information changes](results/continuous/protected_scores.json). Reuse the full-wave and native Stanford caches below (Ali et al., Open-H-RF, CC BY 4.0).

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest test_protected_scores
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python protected_scores.py support_cache
```

## Can a speed-conditioned likelihood transfer to Stanford RF?

**On full-wave simulations the likelihood favors the correct speed field in 119 of 128 paired comparisons.** On Stanford RF, adapting the residual distribution improves missing-channel prediction. Removing the speed term gives nearly the same result. We cannot infer experimental map accuracy from this gain.

![Full-wave speed error, held-out Stanford RF prediction and log scores across adaptation weights](results/continuous/speed_likelihood.png)

| Experimental weight | Masked NMSE ↓ | NMSE without speed term | NLL per complex entry ↓ | NLL without speed term |
|---:|---:|---:|---:|---:|
| 0 | 1.810 | 1.805 | 13.80 | 14.11 |
| .5 | 1.363 | 1.371 | 10.07 | 10.26 |
| .9 | 1.085 | 1.089 | 11.63 | 11.73 |
| 1 | .986 | .974 | 15.53 | 15.55 |

**Forward model.** Reuse the gated full-wave simulation with random channel responses below. Fit 16 whitened principal components z of the speed offset on 128 training maps. Learn a Gaussian likelihood for aligned, RMS-normalized RF with mean m + zB and full residual covariance C from 768 augmented examples. Add an isotropic nugget of 5% of the mean residual variance. With a standard normal prior, integrating z adds B-transpose times B to C. Average over 21 possible common delays by evidence. Predict eight masked traces and infer z from the remaining 24. This is a linear Gaussian surrogate in normalized coordinates.

**Simulation.** On 32 new singles and 32 doubles, each at two scattering contrasts, mean map RMSE falls from 19.66 to 13.67 and 26.81 to 17.22 m/s relative to the prior. Oracle projection gives 2.58 and 4.62 m/s. Compare delay-marginalized likelihood at the true projected map to the preceding test map cyclically at the same contrast. The contrasts share maps, so the 128 comparisons are dependent.

**Unlabeled correction.** Interpolate m and C towards the mean and covariance of 48 tiles from the other two Stanford phantoms. Freeze B and evaluate all four weights on the excluded phantom at 1.4 mm span. Repeat with B set to zero. Experimental covariance can include speed variation and count it twice. Weight .5 gives the best average negative log likelihood in this sweep. Weight 1 gives the lowest average NMSE, still worse than the earlier experimental ridge (.578). These are exploratory RF comparisons on three files without independent local speed labels.

[Simulation records and cross-phantom scores](results/continuous/speed_likelihood.json). Use the native Stanford caches below (Ali et al., Open-H-RF, CC BY 4.0) and the existing full-wave cache, or regenerate the simulations with a C compiler.

```bash
python -m unittest test_speed_likelihood
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python speed_likelihood.py support_cache
```

## Does predicting missing experimental RF identify sound speed?

**Small apertures support prediction on a new phantom. Speed sensitivity remains inconsistent.** With no phase injection, six of nine likelihood optima lie on the search boundary. Only phantom 5 at 4.2 mm recovers all three imposed phase settings.

![Masked RF prediction, coverage and mean likelihood change after differential phase perturbations](results/continuous/masked_field.png)

| Receive span | NMSE, ATS / S4 / S5 | Mean 80% disk coverage | Joint / diagonal NLL per complex entry | Unperturbed optima (m/s) |
|---|---|---:|---:|---|
| 1.4 mm | .770 / .480 / .485 | 77.9% | .584 / .467 | 1380 / 1380 / 1700 |
| 4.2 mm | 1.121 / .820 / .847 | 80.6% | .999 / .891 | 1380 / 1460 / 1540 |
| 7.0 mm | 1.461 / 1.348 / 1.329 | 81.7% | 1.436 / 1.307 | 1700 / 1390 / 1700 |

**Experimental conditional sampler.** Mask eight of 32 traces at 12 frequencies, avoiding reciprocal copies. Reuse 24 tiles per file from the first synthetic-aperture frame at 10–25 mm depth with the gate below. Normalize by observed RMS. Fit complex ridge means per frequency on two phantoms and score the third. Estimate a 96-dimensional residual covariance by predicting each training file from the other, shrinking halfway to its diagonal. Mix a proper complex Gaussian with a shared inverse-gamma variance (shape 4, scale 3). Draw 64 samples per tile for the energy score. The earlier ridge mean is unchanged at 1.4 mm. The diagonal control has lower negative log likelihood at every span. Pooled coverage hides 41.9%, 95.7% and 96.0% at 1.4 mm. NMSE of one corresponds to predicting zero.

**Sensitivity experiment.** Rotate the measured complex channels using the excess two-leg distance to the tile center over twice its depth and the slowness difference from 1540 m/s. Impose 1460, 1540 or 1620 m/s equivalents. Undo candidate phases from 1380 to 1700 m/s in 10 m/s steps and score the withheld traces. The figure averages the ±80 m/s NLL changes at the nominal setting. Using the same phase law in both directions can reproduce relative shifts algebraically. This probe omits refraction and changes in scattering, amplitude and arrival gates. Absolute speed requires independent validation.

[Per-tile scores and complete likelihood profiles](results/continuous/masked_field.json). [Stanford-murine, Ali et al.](https://doi.org/10.25452/figshare.plus.28291988) via Open-H-RF, CC BY 4.0.

```bash
python -m unittest test_masked_field
python -c "from native_data import acquire; [acquire(k) for k in ('SATS','S4','S5')]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python masked_field.py
```

## Do separate transmitter and receiver responses transfer to measured RF?

**Channel randomization improves simulated speed estimates. The frozen model fails to predict missing Stanford RF traces.** With variable responses, mean speed RMSE falls from 16.65 to 14.54 m/s and the field energy score falls from 13.02 to 11.19. Simulated RF prediction error rises slightly. On all three measured phantoms both simulated models exceed the zero-prediction NMSE of one.

![Speed reconstruction, masked simulated RF and transfer to Stanford phantom RF](results/continuous/channel_response.png)

| Missing-trace NMSE ↓ | Common delay | Per-channel model | Fit on other two phantoms |
|---|---:|---:|---:|
| Simulated shared delay | .142 | .228 | — |
| Simulated variable response | .392 | .408 | — |
| Stanford ATS 549 | 1.280 | 1.418 | .770 |
| Stanford phantom 4 | 1.229 | 1.451 | .480 |
| Stanford phantom 5 | 1.276 | 1.447 | .485 |

**Posterior.** Extend the gated full-wave model below. Multiply each channel by separate transmit and receive transfer functions. In each bank draw Gaussian log gains (SD .18), log spectral slopes (.4 per MHz) and timing errors (60 ns before removing the bank mean). The common-only control omits these effects. Train each Gaussian on 768 augmented records at 5–30 dB from 128 maps and two scattering contrasts. Normalize by observed RMS. Fit the joint covariance of observed RF, hidden RF and speed after undoing the simulated common delay. Random effects enter through empirical moments. Marginalize 21 possible common delays over ±500 ns with evidence temperature chosen on validation singles. Use 32 field draws and 64 test maps at two contrasts.

**Transfer.** Hold out eight of 32 complete complex traces in each 4 × 8 aperture. The first synthetic-aperture frame from each Stanford file supplies 24 tiles, six positions at depths 10–25 mm. We exclude reciprocal copies by withholding only receiver indices absent from the transmit set. Use a 4 µs Hann gate around the nominal two-way time and frequencies 1.5–7 MHz, five times the simulated frequencies. The 0.2 mm pitch approximates scaled geometry with a half-pitch transmit offset. Simulated background subtraction, pulse shape and depth distribution differ from the experimental gates. Each score averages per-tile squared complex error divided by target energy.

**Control.** After observing poor transfer, fit a complex ridge predictor per frequency on the other two phantoms. The measured traces contain transferable structure. This control uses experimental training data and predicts RF only. We have no local speed truth on these scans and make no experimental map accuracy claim.

[Per-tile and per-map results](results/continuous/channel_response.json). Data from [Stanford-murine, Ali et al.](https://doi.org/10.25452/figshare.plus.28291988) via [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/stanford-murine), CC BY 4.0. Use the existing full-wave and native caches, or prepare only the three required phantom files.

```bash
python -m unittest test_channel_response
python -c "from native_data import acquire; [acquire(k) for k in ('SATS','S4','S5')]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python channel_response.py support_cache
```

## Can broadband measurements separate delay from speed?

**An explicit delay model recovers most of the performance of a known-delay estimator in this simulation.** At ±350 ns and 5 dB, averaging over possible phase ramps reduces mean map RMSE by 3.83 m/s versus a Gaussian fit to the same unaligned training records. A paired 95% bootstrap interval is 3.09–4.60 m/s (10,000 resamples of 64 maps retaining both scattering contrasts, NumPy seed 64).

![Speed error, timing error and 80% interval coverage with different measurement budgets](results/continuous/phase_delay.png)

Mean map RMSE (m/s) at 5 dB, shown as single / double anomalies. Random delays are uniform within ±450 ns.

| Measurement and estimator | ±350 ns | Random |
|---|---:|---:|
| One bin at 1 MHz, all channels | 19.69 / 26.73 | 19.86 / 27.10 |
| One broadband emission at −1 mm | 12.55 / 15.97 | 11.82 / 16.91 |
| Full, pooled Gaussian | 12.49 / 15.40 | 11.06 / 14.35 |
| Full, marginalize delay | 9.07 / 11.15 | 8.60 / 11.72 |
| Full, known common delay | 8.84 / 10.47 | 8.04 / 10.99 |

**Model.** Reuse the gated full-wave split, random reflectors, receiver jitter, gains and tilt described below. Generate three noisy realizations per training map and contrast at 5–30 dB. Undo the simulated common phase ramp during fitting and learn the joint Gaussian of aligned RF and speed. At inference, evaluate the RF evidence after multiplying by exp(+2πifτ) at 41 equally weighted candidate delays from −500 to 500 ns. Sample the resulting non-Gaussian mixture of conditional fields. Tune evidence temperature and global spread on validation singles only. The previous mixture scored 14.68 / 18.48 at ±350 ns, outside its narrower training range. The matched pooled comparison above controls for this change in range.

**Limits.** One frequency cannot distinguish delays a period apart. Broadband and aperture comparisons also change the number of measurements. The full view uses four transmitters, eight receivers and twelve frequencies. At ±350 ns, average absolute delay error is 72 ns and nominal 80% pixel intervals cover 68.1% / 53.8%. Recovery relies on the shape prior, known homogeneous reference and restricted response family. Arbitrary transducer phase and scattering remain unresolved.

[Per-map diagnostics, including timing and field energy scores](results/continuous/phase_delay.json). Use the same full-wave cache as below.

```bash
python -m unittest test_phase_delay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_delay.py support_cache
```

## How much speed information survives unknown instrument response?

**The pooled Gaussian gives the lowest average map error in six of seven simulated conditions.** A non-Gaussian posterior helps when the residual delay reaches 350 ns, outside training. Even there the 80% intervals cover just 46% of pixels on double anomalies. These are recovery experiments under a restricted prior. They cannot establish uniqueness for arbitrary reflectivity or a blind transducer response.

![Errors, energy scores and pixel coverage across noise and response conditions](results/continuous/unknown_response.png)

Mean spatial RMSE of the posterior mean in m/s, averaged over both hidden scattering contrasts. Each pair reports single / double anomalies. The unconditional mean scores 19.66 / 26.81.

| Residual response | SNR | Pooled Gaussian | Six-component mixture |
|---|---:|---:|---:|
| None | Clean | 4.76 / 6.85 | 6.62 / 9.07 |
| None | 20 dB | 4.90 / 6.97 | 6.69 / 9.31 |
| None | 5 dB | 7.94 / 9.71 | 8.48 / 11.24 |
| ±100 ns | Clean | 6.37 / 8.30 | 7.86 / 10.10 |
| ±100 ns | 20 dB | 6.50 / 8.45 | 7.86 / 10.32 |
| ±100 ns | 5 dB | 9.14 / 11.07 | 9.32 / 12.00 |
| ±350 ns | 5 dB | 15.43 / 19.81 | 14.68 / 18.48 |

**Measurement assumptions.** Reuse the gated full-wave split below (128 training, 32 validation, 32 single and 32 double test maps). Each map has unknown deep scatterers at 2% and 15% squared-slowness contrast. Apply perturbations after homogeneous subtraction to 12 complex bins from 0.3 to 1.4 MHz, four transmitters and eight receivers. Draw the common delay uniformly by strata within ±150 ns during training. Receiver log gain, receiver jitter and common spectral slope have Gaussian standard deviations 0.12, 25 ns and 0.35 per MHz, scaled by the absolute delay divided by 100 ns and capped at full strength. Add complex white noise relative to record RMS at 5–30 dB. The estimator never receives contrast, response or noise labels at test time.

**Conditional sampling.** Fit a joint Gaussian over RF and smooth speed offset in each contrast × delay stratum, then weight the six conditional field distributions by tempered RF evidence. Compare with one joint Gaussian on the same 768 records. Tune temperature and a global spread multiplier on validation singles. Use 64 spatially correlated draws per record for pixel intervals and the field energy score (lower is better).

**Where the gain comes from.** At 350 ns, increasing contrast from 2% to 15% changes the single-anomaly mixture advantage from −0.20 to +1.71 m/s. Over both families the paired RMSE reduction is 1.05 m/s (95% percentile interval 0.40–1.70, 10,000 bootstrap resamples of 64 maps with both contrasts kept together, NumPy seed 63). Energy scores fall from 12.24 / 16.24 to 11.21 / 14.65. At 100 ns and 5 dB the mixture increases energy scores from 6.89 / 8.27 to 7.34 / 9.51. The small test set and known background limit extrapolation.

[Per-map diagnostics](results/continuous/unknown_response.json). Use the same g++ build and cache as the continuous benchmark below.

```bash
python -m unittest test_unknown_response
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python unknown_response.py support_cache
```

## Can RF recover a continuous distribution over speed maps?

**The signal from the speed anomaly itself carries most of the usable information for this estimator.** A continuous model recovers the offset on new simulated maps without a list of candidate lenses. Subtracting the exact field of the unknown anomaly without scatterers leaves little predictive power for this linear estimator.

![First held-out single and double anomalies in the gated experiment, posterior means, correlated draws and mean per-map errors](results/continuous/continuous_speed.png)

| Data supplied | Single RMSE (m/s) | Double RMSE (m/s) | Single coverage | Double coverage |
|---|---:|---:|---:|---:|
| Unconditional field | 19.66 | 26.81 | 86.9% | 70.6% |
| Matched subtraction | 19.41 / 19.40 | 26.70 / 26.67 | 81.0 / 81.0% | 60.5 / 60.6% |
| Full RF | **3.23 / 7.79** | **5.20 / 9.79** | 81.2 / 79.6% | 59.7 / 65.4% |
| Gated RF | 3.36 / 9.02 | 5.49 / 11.31 | 80.2 / 79.9% | 57.2 / 66.9% |

**Full-wave design.** Pairs denote 2% / 15% squared-slowness scatterer contrast. Each of 224 maps has a new realization of deeper scatterers. The background is 1540 m/s. Random signed elliptical Gaussian perturbations vary in amplitude (40–120 m/s per component), center, orientation and both widths. Use 128 single anomalies for fitting, 32 for validation, 32 new singles and 32 double anomalies for testing. Estimate the smooth speed offset on a 25 × 65 grid over depths 1–4 mm and lateral positions ±4 mm. Average the spatial RMSE of each posterior mean. There is no added measurement noise.

**Controls.** Use 12 complex frequency bins from 0.3 to 1.4 MHz for four emissions and eight receivers. Full RF subtracts the same homogeneous response from all cases. Matched subtraction removes each medium's scatterer-free signal, including its anomaly response. For the gated control rerun all simulations, taper the perturbation to zero above 1 mm depth (zero through 0.5 mm), and suppress early arrivals until homogeneous travel time plus 2.6 microseconds, with a 0.6 microsecond ramp. This changes two conditions together. Gating cannot guarantee perfect isolation of reflected waves.

**Conditional distribution.** Fit a regularized empirical joint Gaussian of complex RF (real and imaginary channels) and the speed field separately for each input and contrast. The conditional mean is ridge regression. Sample spatially correlated offsets using the covariance factor in training-sample coordinates. Use validation maps for the regularizer and one global width multiplier. The low-rank covariance is shared across observations within an arm. The family of training shapes constrains what the model can represent. Nominal 80% pixelwise intervals undercover on two anomalies. The earlier finite-state lens benchmark addresses a different question.

[Per-map errors, peak and coverage checks](results/continuous/continuous_speed.json). The script uses g++ and caches both full-wave runs locally.

```bash
python -m unittest test_continuous_speed
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python continuous_speed.py support_cache
```

## Can a continuous reflectivity prior identify a localized speed perturbation?

**The continuous model identifies all 10 previously unseen two-cluster cases at both contrasts.** On the full 30-map test, it improves reflectivity relative to pooled power. A difference in local speed error remains uncertain.

![Map error, five-state classification and speed error in the lens region](results/continuous/local_lens.png)

| Reflectivity model | Relative map error | Lens state correct | Local speed RMSE (m/s) | Log score vs uniform (bits) |
|---|---:|---:|---:|---:|
| Pooled power | .916 / .916 | 29 / 27 | 1.90 / 5.73 | 1.72 / 1.30 |
| Discrete templates | .810 / .828 | 28 / 25 | 2.36 / 8.60 | 1.41 / .64 |
| Continuous power | .807 / .812 | 30 / 27 | .12 / 4.90 | 2.32 / 2.09 |
| Known map | — | 30 / 30 | <.01 / <.01 | 2.32 / 2.32 |

**New full-wave experiment.** Each entry gives 2% / 15% squared-slowness contrast. Keep paired maps together. Fix the background at 1540 m/s. Five equiprobable possibilities include no anomaly or a Gaussian lens of either sign (±100 m/s) centered at x = ±1.35 mm and z = 2.55 mm, with lateral and axial standard deviations of 1.05 and 0.65 mm. Simulate all 80 scatterer maps anew and subtract the matching scatterer-free field. This privileged step removes direct lens echoes. Inference uses four emissions, eight receivers and three frequencies with a separate straight-path Born operator. Lens shape and contrast level are known. This is a finite identification test with no added noise. The previous uniform-speed benchmark below addresses a different target.

**Generative model.** Learn eight Gaussian principal coordinates of smoothed log power from 50 single-cluster maps. Normalize each decoded field to mean training energy and blend in 20% pooled power. Draw signed reflectivity by modulating a correlated Gaussian field with this RMS. Marginalize it analytically conditional on power and integrate the latent coordinates with 128 scrambled Sobol points. Use a single calibration for all priors at each contrast. Test on 20 new single clusters and 10 previously unseen two-cluster geometries. On those ten, discrete templates identify 8 / 7 states and pooling identifies 9 / 9.

**Limits.** Average each map's RMSE of the posterior mean in x = [−4,4], z = [1,4] mm. For continuous minus pooled, paired 95% bootstrap intervals span [−5.12,.07] / [−3.79,2.04] m/s. For relative map error they are [−.161,−.061] / [−.154,−.060] (10,000 resamples of 30 maps, seed 61). At high contrast, 32, 64 and 128 draws give 6.60, 5.62 and 4.90 m/s. The last two posterior distributions differ by .048 mean total variation. Numerical convergence remains uncertain.

[Per-map probabilities and quadrature checks](results/continuous/local_lens.json). Requires g++ and the CPU dependencies.

```bash
python -m unittest test_local_lens
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python local_lens.py support_cache
```

## What if B-mode and RF use exactly the same data?

**Spatial templates improve signed reflectivity. The pooled reference retains the lowest mean speed error.** We focus the same 96 complex measurements used in the likelihood, with four emissions, eight receivers and three frequencies. The B-mode image is a deterministic function of those measurements and supplies no independent evidence.

![Speed, reflectivity and sampling errors at two contrasts](results/continuous/shared_emissions.png)

| Model | Speed MAE (m/s) | Relative map error | Joint total variation |
|---|---:|---:|---:|
| Pooled training RMS | **1.96 / 4.88** | .921 / .922 | — |
| Exact template mixture | 2.53 / 5.43 | .819 / .826 | 0 / 0 |
| Reuse B-mode weights as evidence | 2.50 / 5.43 | .804 / .816 | .158 / .168 |
| 16 uniform draws | 2.59 / 5.35 | .838 / .843 | .738 / .716 |
| 16 B-mode draws with correction | 2.96 / 5.59 | .819 / .828 | .431 / .408 |

**Joint model.** Entries give 2% / 15% squared-slowness contrast. Use the same 50 training maps and 30 test maps below. For each training map, blur squared reflectivity with a four-pixel Gaussian, normalize to mean training energy and mix in 20% pooled power. Draw a uniform template and a uniform background speed independently. Multiply the correlated Gaussian field by the square root of the template. Integrate the field analytically in the calibrated linear RF model, retaining the log determinant. Enumerating all 250 combinations is exact under this approximate model. The forward data come from full-wave simulations with known background subtraction, lens and contrast.

**Proposal.** Train a spatial CNN on focused envelopes from the three retained bands. Convert overlaps of predicted power with templates to proposal probabilities using a softmax of 20 times the Bhattacharyya coefficient and 15% uniform exploration. For each draw divide the speed-marginal evidence by the proposal mass and normalize across draws. This estimator is biased at finite sample size. Reuse instead multiplies the evidence by the proposal mass and changes the target. Its slightly lower map error can reflect model mismatch.

**Checks.** Joint total variation compares the template and speed distribution with enumeration. The conditional speed law is exact given the template. Report mean errors over 64 repetitions per map using cached evidence, without claiming a runtime gain. At 16 draws the speed-only total variation changes from .028 / .059 to .035 / .058. The map improvement over pooling comes from the mixture. The matched B-mode proposal helps approximate it. For exact minus pooled map error the paired 95% bootstrap intervals are [−.163, −.043] / [−.146, −.049]. For speed MAE they span [−1.21, 2.49] / [−2.23, 3.18] m/s (10,000 resamples of 30 maps, NumPy seed 60 per comparison). The previous disjoint B-mode experiment uses more frequency bins.

[Per-map errors, proposal and posterior masses](results/continuous/shared_emissions.json). Use the same simulation cache as below.

```bash
python -m unittest test_shared_emissions
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python shared_emissions.py support_cache
```

## Can a B-mode image locate an unfamiliar scatterer region?

**The conditional prior improves signed reflectivity error on 27 of 30 test maps at each contrast. For scalar speed the lowest error comes from keeping all four RF emissions.** These simulations vary the location of the scattering region across cases.

![First test map, disjoint B-mode and predicted RMS, then centroid, speed and map errors](results/continuous/moving_support.png)

| Input and prior | Centroid error (mm) ↓ | Speed MAE (m/s) ↓ | Relative map error ↓ |
|---|---:|---:|---:|
| Two RF, pooled training RMS | 0.820 / 0.820 | 4.99 / 10.85 | 0.929 / 0.936 |
| Two RF, conditional B-mode | **0.316 / 0.319** | 3.85 / 9.54 | **0.723 / 0.744** |
| Two RF, wrong B-mode | 0.926 / 0.934 | 18.09 / 24.10 | 1.277 / 1.177 |
| Four RF, pooled training RMS | 0.820 / 0.820 | **1.96 / 4.88** | 0.921 / 0.922 |

**New full-wave data.** Entries give 2% / 15% squared-slowness contrast. Keep paired contrasts together. Generate 80 maps with randomly positioned and rotated clusters of signed scatterers. Train on 50 single-cluster maps. Test on 20 new single clusters and 10 two-cluster cases never seen in training. Each split balances the five background speeds. The matched background and lens are known. The signal has no added noise. The prior centroid is the center of predicted power compared with the center of squared ground-truth contrast.

**Conditional distribution.** Focus the full bandwidth of emissions 2 and 4 at 1540 m/s, sum coherently, normalize the envelope and clip to 40 dB. A convolutional network fits a spatial softmax by cross-entropy against normalized squared contrast. Multiply by mean training energy and take the square root to form a spatial scale for a correlated Gaussian field. Marginalize this field in the three-band likelihood of emissions 1 and 3. For the mismatched control swap images between maps at identical speed, contrast and cluster count. Four RF uses all emissions in the likelihood without a B-mode prior.

**Interpretation.** The overlap between predicted and true normalized power (Bhattacharyya coefficient) rises from 0.377 to 0.678 / 0.677. On two clusters it reaches 0.632 / 0.629. At 2% contrast, the centroid error on two clusters changes only from 0.459 to 0.446 mm because their center is near the middle of the field. For the speed MAE difference versus two RF, 95% paired bootstrap intervals span −4.38 to +2.03 and −5.97 to +3.14 m/s (10,000 resamples of 30 maps, seed 59). A speed benefit is uncertain. This test uses simulated B-mode and estimates one background speed.

[Training loss, speed probabilities and per-map metrics](results/continuous/moving_support.json). Requires g++ with C++17 and PyTorch. The simulation cache is generated locally.

```bash
python -m unittest test_moving_support
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python moving_support.py support_cache
```

## Does a neural reflectivity prior improve the physical likelihood?

**Learning the spatial scale of reflectivity lowers speed error in this simulator. A simple empirical scale map with the old Gaussian kernel gives the lowest error.** Artificially shifting the learned envelope severely degrades both speed and map recovery.

![Learned spatial amplitude, background speed error and signed reflectivity error across 60 held-out maps](results/continuous/neural_scattering.png)

| Prior | Speed MAE at 2% / 15% (m/s) ↓ | Log gain over uniform (bits) ↑ | Relative map error ↓ |
|---|---:|---:|---:|
| Stationary Gaussian | 8.98 / 15.20 | 0.70 / −0.02 | 0.930 / 0.953 |
| Empirical spatial RMS + Gaussian kernel | **2.51 / 6.67** | **1.91 / 1.36** | **0.884 / 0.902** |
| Learned kernel only | 15.43 / 22.04 | −8.40 / −8.19 | 1.024 / 1.020 |
| Learned envelope and kernel | 4.44 / 8.53 | 1.39 / 0.74 | 0.926 / 0.931 |
| Shifted learned envelope | 22.30 / 27.40 | −54.56 / −33.69 | 1.380 / 1.261 |

**Hybrid model.** Generate a signed field by convolving white Gaussian innovations with a unit-norm kernel and multiplying by a spatial amplitude. Two coordinate networks fit the amplitude and symmetric kernel to pixel RMS and spatial correlations from 60 full-wave training maps. The resulting prior is Gaussian with nonstationary covariance. With L the field generator and G the whitened three-band Born operator, the data covariance is I + (GL)(GL)ᵀ. Integrate the field analytically, retain the determinant in the likelihood, then average the conditional maps over five speeds. All methods use four emissions, eight receivers and identical training-only contrast-specific gain and residual fits.

**Evaluation.** Train on seeds 5500–5559. On the previous 20 test maps (5560–5579), speed MAE falls from 11.98 / 20.48 to 5.31 / 11.15 m/s with the neural prior. The table also includes the previous CNN validation maps (5580–5599) and 20 fresh maps (5600–5619). On the fresh subset alone the corresponding pairs are 7.31 / 12.83 and 3.51 / 6.45 m/s. Empirical RMS gives 2.63 / 6.29 m/s on that subset. Both contrasts reuse the same 60 held-out maps.

**Limits.** The training and test simulations share a fixed scatterer region, known lens, matched background subtraction and a discrete background speed. The shifted control rolls the envelope by 21 rows and 36 columns. Its large negative scores expose overconfidence when spatial support is wrong. Relative reflectivity errors remain near one. Local speed recovery and transfer to experimental RF remain unverified.

[Learned envelope, kernel, training loss and per-map probabilities](results/continuous/neural_scattering.json). Requires PyTorch and g++ with C++17. Reuses or generates 120 simulations in the local RF cache.

```bash
python -m unittest test_neural_scattering
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python neural_scattering.py
```

## What does a joint posterior learn from the full complex spectrum?

**Full RF improves the signed reflectivity estimate over an otherwise identical three-band network. The speed estimate barely improves over a constant 1540 m/s.** The previous four-emission likelihood retains the lowest speed error.

![Held-out signed contrast and posterior means, speed error, relative map error and active-pixel coverage](results/continuous/rf_posterior.png)

| Model | Speed MAE at 2% / 15% (m/s) ↓ | Relative map error ↓ | 80% coverage where abs(q) > 0.2 |
|---|---:|---:|---:|
| Three-band CNN | 24.03 / 24.03 | 0.977 / 0.977 | 25.5% / 25.6% |
| Full-spectrum CNN | 23.13 / 23.14 | 0.934 / 0.934 | 55.6% / 55.0% |
| Previous four-emission Gaussian likelihood | 11.98 / 20.48 | 0.935 / 0.969 | — |

**Supervision.** Generate 100 independent signed contrast maps with the 2-D scalar wave solver at two squared-slowness contrasts. Keep both versions together. Train on seeds 5500–5559, choose epochs on 5580–5599 and reuse the previous test maps 5560–5579. The unknown speed is a background scalar on five grid points from 1500 to 1580 m/s, with a known +100 m/s lens. No additive noise or auxiliary B-mode is used. The simulator supplies a matched background trace for subtraction.

**Input and model.** Use all 501 nonnegative complex frequency bins from 1,000 samples on every one of 4 × 8 transmit–receive pairs. A fixed straight-ray focusing layer samples analytic traces at candidate travel times on a 22 × 37 grid. Normalize each case jointly over speeds and channels. This compresses the original matrix before learning. A shared CNN receives all real and imaginary channels plus four local moments. It predicts speed probabilities and a 43 × 73 diagonal Gaussian field for signed contrast q given speed. Train with speed cross-entropy plus mean pixel Gaussian NLL at the true speed. Mix three seeds and marginalize speed for the reported map. The matched control keeps only 0.75, 1 and 1.25 MHz. The older Gaussian likelihood uses separate contrast-specific calibration.

**Limits.** The full-spectrum log score gains 0.102 and 0.077 bits over uniform on the 20 test maps per contrast. A zero map has relative error one. Mean 80% coverage reaches 95.1% and 95.0% overall, masking undercoverage on the strongest scatterers. The test does not establish local sound-speed recovery.

[Training curves, speed probabilities and per-map results](results/continuous/rf_posterior.json). Requires g++ with C++17 and PyTorch. The simulation cache is generated locally.

```bash
python -m unittest test_rf_posterior
python rf_posterior.py
```

## Can a noisy B-mode image constrain joint reconstruction?

**B-mode brightness provides a weak spatial constraint. At low contrast, retaining all four RF emissions yields a better speed estimate.** This test removes the exact block averages used below. It provides only a simulated B-mode image and RF observations at inference.

![Speed errors, log score gains and relative reflectivity errors on new acoustic simulations](results/continuous/joint_bmode.png)

| Inference input | Speed MAE, 2% | Speed MAE, 15% | Map error, 2% | Map error, 15% |
|---|---:|---:|---:|---:|
| Two RF emissions | 16.85 | 21.79 | 0.964 | 0.977 |
| Two RF + clean B-mode | 14.88 | 20.15 | 0.922 | 0.949 |
| Two RF + noisy B-mode treated as clean | 15.24 | 19.94 | 0.938 | 0.960 |
| Two RF + uncertainty model | 15.10 | 20.56 | 0.941 | 0.964 |
| Two RF + mismatched B-mode | 15.70 | 20.43 | 0.967 | 0.976 |
| Four RF emissions | 11.98 | 20.48 | 0.935 | 0.969 |

**Data and split.** Run the full-wave solver on 80 maps at each contrast. Use 60 maps (seeds 5500–5559, including the previous 40) for fitting and 20 new maps (5560–5579) for evaluation. Each speed in the 1500–1580 m/s grid has four test maps. The lens, contrast regime and acquisition geometry are given. Emissions 1 and 3 supply the complex RF likelihood. Backproject the other two coherently across three bands at a fixed 1540 m/s to form a log-envelope image. This is a synthetic B-mode approximation from background-subtracted echoes.

**Joint model.** Fit a Gaussian field smoothing width, training-only gains and residual scales. Eight brightness bins learn local reflectivity second moments. With independent 6 dB Gaussian brightness errors, average the bin variances under their posterior weights. This moment approximation modulates Gaussian innovations before spatial smoothing. Integrate the resulting real field for each candidate speed, then average the conditional signed maps over the speed posterior. The mismatched control uses all 19 wrong auxiliary maps per test case.

**Limits.** Report posterior mean speed MAE in m/s and mean relative L2 error of the signed contrast map. With uncertainty, the log score gain over uniform rises from 0.025 to 0.277 bits at 2% relative to two RF emissions. At 15%, the mismatched control achieves similar speed error and the noisy image treated as clean gives a smaller error. Map errors remain close to the zero-map value of one. No measured B-mode data enter this test.

[Calibration tables and per-map predictions](results/continuous/joint_bmode.json). Requires g++ with C++17.

```bash
python -m unittest test_joint_bmode
OPENBLAS_NUM_THREADS=1 python joint_bmode.py
```

## How much speed information survives uncertain reflectivity?

**Without spatial observations of the map, the learned prior is less accurate than the white control.** With 98 exact local averages, the correlated prior gives much better speed probabilities than white reflectivity. Those averages are privileged simulation data.

![Log scores and speed errors under white and learned Gaussian priors as local means are revealed](results/continuous/wave_prior.png)

| Reflectivity constraint | Bits at 2% | MAE at 2% | Bits at 15% | MAE at 15% |
|---|---:|---:|---:|---:|
| Uniform speed reference | 0.00 | 24.00 | 0.00 | 24.00 |
| White, no map data | 1.17 | 5.99 | −0.33 | 13.25 |
| Learned, no map data | 0.41 | 8.91 | −0.44 | 14.70 |
| Learned + 32 means | 0.78 | 7.62 | −0.22 | 13.36 |
| Learned + 72 means | 0.62 | 5.93 | −0.37 | 8.97 |
| White + 98 means | −1.20 | 4.72 | −4.34 | 7.48 |
| Learned + 98 means | 2.20 | 0.91 | 1.74 | 2.33 |
| Known map | 2.32 | <0.01 | 2.32 | <0.01 |

**Split and physics.** Simulate 40 new maps with the independent 2D acoustic solver below, at both contrasts. Use seeds 5500–5519 to fit the model and 5520–5539 only for evaluation. Each split has four maps per speed from 1500 to 1580 m/s in 20 m/s increments. A known 100 m/s lens is present throughout. For each contrast, regress a complex gain per band on the training wave fields and estimate residual variance per quadrature. Gains remain fixed at inference. The new likelihood retains absolute phase across frequencies, so its errors are not directly comparable to the profiled inversion below.

**Prior and conditioning.** Estimate map standard deviation (0.153) and Gaussian smoothing width (0.180 mm) from training contrast maps. Propagate this real Gaussian field jointly across all three frequencies using one straight-path Born operator. Compare independent pixels at the same marginal scale. Integrate the conditional Gaussian analytically after revealing exact means over 0, 8, 32, 50, 72, 98 or 128 blocks in a 43 × 73 pixel crop. The partitions are not nested. Grid alignment can affect this curve.

**Reading the scores.** MAE is the mean absolute error of posterior mean speed in m/s. Bits average log2 of five times posterior mass at the correct candidate. This is a predictive log score relative to a uniform speed prior, bounded above by log2(5). Negative values indicate worse log prediction than uniform. The score is not a direct measurement of mutual information. The coarse on-grid, noise-free speed task saturates with dense map data. No experimental reflector measurements are assumed available.

[Per-map log probabilities, speed errors and fit parameters](results/continuous/wave_prior.json). Use g++ with C++17 and the existing Python dependencies.

```bash
python -m unittest test_wave_prior test_independent_wave
OPENBLAS_NUM_THREADS=1 python wave_prior.py
```

## How far does the inverse model depart from a full acoustic wave simulation?

**At weak contrast the known reflector map gives a speed error below one grid step on average. The previous type of unknown-reflectivity likelihood misses by 47.8 m/s.** Both estimators receive the lens geometry and peak. They also differ in their forward kernels and amplitude assumptions, so the gap cannot be attributed to map knowledge alone.

![Known reflector and lens maps, field discrepancy and example speed profiles](results/continuous/independent_wave.png)

| Peak squared-slowness perturbation | Grid tangent error | Straight-path error | Known map MAE | Marginal model MAE |
|---|---:|---:|---:|---:|
| 2% | 1.90% | 6.21% | 0.28 m/s | 47.78 m/s |
| 15% | 13.91% | 14.03% | 6.94 m/s | 56.67 m/s |

**Independent data.** A constant-density 2D acoustic time solver uses fourth-order spatial differences, second-order time stepping and an absorbing edge layer. Generate speed (c + peak × lens)/sqrt(1 + contrast × q) for three signed maps q of 15 inclusions, three background speeds (1500, 1540, 1580 m/s), lens peaks of 0 or 100 m/s and two contrasts. Subtract the corresponding background traces. Use four point sources, eight receivers, a 1 MHz Ricker pulse and three bands (0.75, 1, 1.25 MHz). These are 36 noise-free synthetic cases with known scalar scattering contrast. Density, attenuation and out-of-plane scattering remain unmodelled.

**Two checks.** Compare the nonlinear scattered field to the derivative on the same grid using relative L2 error. Separately fit one complex gain per band for the straight-path Born prediction using 2D Green functions and report the root mean square of band-relative errors. These residuals have different normalizations and do not add. At 2% the straight-path mismatch rises from 5.20% to 7.23% with the lens. Halving grid spacing from 0.10 to 0.05 mm reduces those errors on one map at 1540 m/s from 5.03% to 3.92% and 6.65% to 5.92%. All four repeated speed estimates stay unchanged. Discretization contributes to the residual.

**Inversion.** Search 1440 to 1680 m/s every 5 m/s. Minimize the profiled residual with known q or maximize a phase-based Gaussian likelihood integrated over 51 independent complex scattering sites and three signal fractions. The table gives mean absolute error in background speed. The true speeds lie on the search grid. This does not establish local speed recovery from measured signals.

[Profiles, estimates and refinement runs](results/continuous/independent_wave.json). A C++17 compiler (g++) is required. The executable code builds in a temporary directory.

```bash
python -m unittest test_independent_wave
python independent_wave.py
```

## Can a learned correction make information predict speed accuracy?

**Across 24 Waterloo masks the rank correlation between expected information and transmission error moves from +0.340 to +0.282.** A useful ranking would associate larger information with *smaller* error. The correction slightly improves the mean log score of the recorded matrices, but the design rule still selects the same receivers and emissions.

![Inner validation, expected information versus reference error and selected mask errors on three held-out Waterloo recordings](results/continuous/discrepancy_design.png)

| Covariance | Mean log score per entry ↑ | Information, selected mask (bits) | Selected MAE (m/s) ↓ | Central control MAE (m/s) ↓ |
|---|---:|---:|---:|---:|
| Propagation model | −0.94002 | 0.350 | 48.02 | 46.72 |
| Cross-fitted correction | −0.93881 | 0.328 | 47.06 | 46.74 |

**Learning.** Leave each calf recording out. On the other two, estimate a complex second moment across 24 regions per file and band. Normalize its trace to 32 and shrink 10% toward identity to obtain H. The corrected covariance is (1−w) V(c, stretch, power) + w H. This represents a speed-independent component of the discrepancy. It can absorb real signal. We fit neither a spatial speed map nor a change in the wave equation.

**Nested validation.** Swap the two training files and maximize their mean prior-predictive log density over four disjoint eight-channel subsets. The original grid with increments of 0.25 up to 0.75 plus 0.90 always chose zero. An exploratory refinement adds 0.025, 0.05, 0.10 and 0.15. Weights selected for held-out W10, W13 and W15 are 0.10, 0.05 and 0.025. Refit H on both training files. Report the held-out log score averaged across all masks, omitting the common complex Gaussian constant. References enter only the final error comparison.

**Design audit.** Repeat the earlier seven-speed experiment with 96 pilot and 288 validation draws. Use shared physical draws across models and independent complex draws for the correction. Every fold selects TX 1 and 4 (−2° and +1°) and edge receivers 1, 2, 7 and 8. The control uses TX 1 and 2 and receivers 3–6. Corrected means are 1553.75, 1503.73 and 1529.69 m/s. Spearman correlations use mean validation information and mean absolute error across the three files for each mask. The masks overlap heavily and the sample is small. Neither ranking supports a change to the acquisition protocol.

[Code](discrepancy_design.py) · [Tests](test_discrepancy_design.py) · [Inner scores, estimated speeds and rankings](results/continuous/discrepancy_design.json)

Reuse the Waterloo field tiles and the archived aperture design results.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python discrepancy_design.py
python -m unittest test_discrepancy_design
```

## Which transmit and receive pairs carry speed information?

**The model favours receivers near the aperture edges. Its preferred configurations increase speed information in matched simulations but fail to reduce reference error on Waterloo or UNC.** Acquisition design is sensitive to the assumed scattering law.

![Expected information for 24 designs in two geometries, with reference errors and pilot choices marked by stars](results/continuous/aperture_info.png)

| Geometry and design | Information (bits) | Matched MAE (m/s) | Reference MAE (m/s) |
|---|---:|---:|---:|
| Waterloo TX 1,2 / centre | 0.104 | 42.04 | 46.72 |
| Waterloo TX 1,4 / edges | 0.350 | 37.60 | 48.02 |
| UNC TX 1,2 / centre | 0.106 | 47.19 | 106.58 |
| UNC TX 2,4 / edges | 0.699 | 26.97 | 118.47 |

**Design.** Compare all six pairs of four stored emissions with four subsets of four receivers. Each design keeps eight complex channels per band. One-based receiver indices are 3,4,5,6 (centre), 1,2,7,8 (edges), 1,3,5,7 (Even in zero-based indexing) and 1,4,5,8 (split). Indices refer to the local tiles. Waterloo steering angles in stored order are −2°, 0°, −1°, +1°. UNC uses local source positions. These are retrospective subsets of the cached matrix.

**Objective.** Average the KL divergence in bits between speed posterior and prior, computed as KL(posterior || prior). Share speed and aperture stretch across 24 regions, integrate over 51 complex scatterers per band and average over three signal fractions per region. The previous priors are discretized on seven speeds from 1420 to 1660 m/s in 40 m/s steps and five aperture scales. One UNC target lies below this coarse grid. Use the same synthetic full matrices for all masks. Choose each design on 96 prior draws and estimate its information on 288 fresh draws. Monte Carlo standard errors for the selected designs are 0.017 and 0.031 bits.

**Validation.** The highest Waterloo validation value is still TX 1,4 with edge receivers. UNC TX 1,3 with edges reaches 0.728 bits, only 0.029 above the pilot choice (paired standard error 0.037). A unique UNC winner is unresolved. The selection rule sees neither the measured fields nor the reference speeds. Score the frozen choices against three Waterloo calf through-transmission values and eight UNC Fullwave radial-map means. Their targets differ. The high information under the prior does not establish a reliable experimental acquisition rule. Previous 16-channel benchmarks remain below.

[Code](aperture_info.py) · [Tests](test_aperture_info.py) · [All configurations and estimates](results/continuous/aperture_info.json)

Reuse the native tiles and the earlier reference archive.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python aperture_info.py
python -m unittest test_aperture_info
```

## Does joint inference agree with an independent transmission measurement?

**On three Waterloo calf recordings, marginalizing aperture scale and reflectivity power gives a mean absolute error of 32.79 m/s versus 36.11 m/s for a constant 1540.** Only W13 improves over the constant. The transmission path differs from the pulse-echo paths, and the intervals are wide.

![Waterloo transmission comparisons, joint speed and aperture posterior for W13, and errors by dataset](results/continuous/joint_reference.png)

| Recording | Through transmission | Joint mean | Central 80% interval | Effective aperture scale |
|---|---:|---:|---:|---:|
| W10 | 1568.38 | 1535.11 | 1440–1630 | 1.0002 |
| W13 | 1582.52 | 1564.02 | 1460–1630 | 0.9959 |
| W15 | 1577.44 | 1530.82 | 1480–1580 | 1.0002 |

**Data and reference.** Use the first two emissions and eight receivers at each of 24 regions, in three bands. Use the same normalized fields as the preceding experiments. Score Waterloo against the scalar through-transmission field in each acquisition. For eight UNC Fullwave simulations compare to the file mean of 24 radial harmonic speeds derived from stored maps. The first map row extends back from 5 mm by assumption. Neither reference enters the likelihood. The two datasets have different targets. Stanford files are excluded because they lack a verified acquisition-specific measurement here.

**Joint law.** Share one effective speed and one lateral aperture stretch across regions in a file. Move the focus along the local normal with speed to follow nominal echo time. Scale receiver positions and synthetic transmit origins tangentially about the tile centre, preserving plane-wave steering slowness. For each band draw independent complex Gaussian reflectivities at 17 lateral sites and three axial offsets. Integrate them out using covariance (1−α)I + αAAᴴ, with A the phase propagation matrix normalized by √51. Integrate the power fraction independently per region over 1%, 5% and 20%. The effective stretch ranges from 0.96 to 1.04 with a Gaussian prior of scale 0.02 about one. Speed ranges from 1380 to 1660 m/s with a Gaussian prior centred at 1540 m/s and scale 60 m/s.

| File-level MAE (m/s) | Constant | Fixed | Geometry | Joint | Flat speed prior |
|---|---:|---:|---:|---:|---:|
| Waterloo | 36.11 | 37.02 | 38.45 | 32.79 | 59.30 |
| UNC simulations | 100.49 | 92.44 | 91.23 | 93.70 | 75.88 |

Fixed holds stretch at one and power at 5%. Geometry integrates stretch only. Ray in panel A is the previous travel-time comparator with its own speed grid and prior. Joint's independent tile estimates on UNC give 98.34 m/s MAE. In a separate matched simulation using 12 draws per setting, the Waterloo geometry yields mean estimates of 1520 and 1535 m/s for inputs of 1440 and 1580 m/s with stretches of 0.98 and 1.02. Both estimated stretches are near 1.001. The data weakly constrain these parameters even within the model. The scalar estimates do not establish local speed recovery.

[Code](joint_reference.py) · [Tests](test_joint_reference.py) · [Joint probabilities, nuisance estimates and independent references](results/continuous/joint_reference.json)

Reuse the native field tiles and archived wave-field controls below.

```bash
OPENBLAS_NUM_THREADS=1 python joint_reference.py
python -m unittest test_joint_reference
```

## Does wave propagation improve the reflection distribution?

**A travel-time rotation gives a higher mean conditional log score than angular-spectrum transport in all three datasets.** The wave model improves slightly on a fixed field for UNC and Waterloo but loses ground on Stanford. The inferred speed remains sensitive to how a perturbation is imposed.

![Held-out log gains and responses to matched simulations and two transformations of measured fields](results/continuous/wave_field.png)

| Dataset | Fixed gain | Ray gain | Wave gain | Wave matched response | Wave response to ray / wave perturbations |
|---|---:|---:|---:|---:|---:|
| UNC liver | 0.00971 | 0.01228 | 0.01062 | 0.210 | −0.074 / 0.015 |
| Stanford murine | 0.21229 | 0.21397 | 0.20431 | 0.458 | −0.654 / 0.981 |
| Waterloo muscle | 0.01306 | 0.01465 | 0.01366 | 0.064 | −0.035 / 0.084 |

**Physical constraint.** Estimate a separate complex field covariance per band and region from the other files, using the Fixed control below. At 1540 m/s use a minimum-norm angular decomposition of the sampled aperture. Transport 81 plane waves at fixed tangential slowness with longitudinal wavenumber satisfying k_z² = (ω/c)² − k_x². Use the measured aperture coordinates, fixed echo time and a homogeneous medium. Transport both receive and transmit indices. For Waterloo keep the transmitted plane waves at fixed horizontal slowness. Preserve the empirical trace per band and add the same 90% white residual. Ray rotates each entry by the exact geometric delay change. Both recover Fixed at 1540 m/s.

**Prediction.** Hold out each of 14 files in turn. Use the first two emissions for normalization and for one speed posterior shared over 24 regions, with a Gaussian prior centred at 1540 m/s and scale 40 m/s on a 1460–1620 grid in 10 m/s steps. Integrate over speed to predict the other two emissions. Region-wise log gains are relative to white noise in nats per hidden complex sample. In the first panel, subtract Fixed. Dots show files and bars show means.

**Sensitivity.** Divide the posterior mean difference for ±20 m/s by 40 m/s. One denotes full response. Use 64 paired synthetic draws under each model, then separately transform the measured matrices using either propagation law. Wave injection mixes the full aperture before selecting the inputs and renormalizing. It is an internal sensitivity check excluded from the prediction score. On Stanford the individual Wave responses to wave injection are 0.003, 1.464 and 1.477. Their mean near one hides large errors. No reference tissue speed enters these checks. The model tests a single effective speed over small submatrices and cannot resolve a heterogeneous map.

[Code](wave_field.py) · [Tests](test_wave_field.py) · [Speed posteriors, prediction and sensitivity by file](results/continuous/wave_field.json)

Reuse the native field tiles and archived matrix-field controls below.

```bash
OPENBLAS_NUM_THREADS=1 python wave_field.py
python -m unittest test_wave_field
```

## Can a field model predict the missing reflection matrices?

**A simple covariance learned separately in each frequency band gives the best mean log score of the five models below on all three datasets.** On Stanford it reduces normalized error from 1.0025 to 0.9441. The advantage varies across files. The fitted phases still fail to recover the full imposed speed change.

![Hidden-emission scores and response to phase perturbations by file and dataset](results/continuous/matrix_field.png)

| Dataset | Born gain | Pooled | Split | Local | Fixed | Fixed NMSE | Fixed response at ±5 / ±40 m/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| UNC liver, 8 files | 0.00844 | 0.00149 | 0.00413 | 0.00210 | 0.00971 | 1.0021 | 0.228 / 0.056 |
| Stanford murine, 3 | 0.02643 | 0.05909 | 0.08903 | 0.09030 | 0.21229 | 0.9441 | 0.251 / 0.216 |
| Waterloo muscle, 3 | 0.00562 | 0.00574 | 0.00553 | 0.00385 | 0.01306 | 0.9818 | 0.029 / −0.014 |

**Field generator.** For each of 24 regions per recording, concatenate three nominally focused 8-receiver by 4-emission complex matrices. Learn modes directly from the training fields. A sample is the sum of independent circular complex Gaussian mode coefficients scaled by the square roots of their empirical eigenvalues and an isotropic Gaussian residual, with respective power multipliers α and 1−α. This avoids assigning a set of discrete scatterer positions. It still uses a nominal propagation time and finite aperture. Each test band uses the first two emissions for normalization. Gaussian conditioning gives the mean and full joint covariance of the other 48 complex entries. The code samples that distribution and checks marginal coverage.

**Controls.** Hold out each file within its own acquisition family. Born uses the archived three-frequency scatterer fit below. Pooled averages regions uniformly. Local uses a geometry kernel. For both, select a rank cap of 4, 12 or 96 and α of 0.025, 0.10, 0.25 or 0.50 by inner file holdout on training data. Split zeros the cross-band blocks of Local with the same settings. Fixed uses the previous per-band empirical control with all modes and α = 0.10. Gains are relative to white noise in nats per hidden complex sample. Dots show files and bars show means. The fixed control's 80% circular regions cover 78.8%, 80.7% and 83.7% of entries, respectively.

**Limit.** Only one inner training file remains for Stanford and Waterloo. Local beats Born on 5 of 14 files. The speed diagnostic refits the same four-emission regularized model with a shared delay screen after imposing linearized phase perturbations. Unit response would indicate complete recovery. This test neither establishes absolute tissue speed nor reconstructs the full native aperture.

[Code](matrix_field.py) · [Tests](test_matrix_field.py) · [Inner scores, coverage, prediction and speed diagnostics](results/continuous/matrix_field.json)

Reuse the native field tiles and the archived frequency prior results.

```bash
OPENBLAS_NUM_THREADS=1 python matrix_field.py
python -m unittest test_matrix_field
```

## Does a learned spectral prior recover speed on recorded echoes?

**The fitted prior raises local Fisher information by a factor of 1.22–2.16 relative to independent bands. It fails to recover known phase perturbations on the held-out RF.** Sharing spectral coefficients improves the internal sensitivity of the model, with little benefit for predicting hidden emissions.

![Log gains on held-out emissions, model Fisher information and response to speed perturbations](results/continuous/frequency_prior.png)

| Four emissions | Diagonal Fisher | Learned Fisher | Log gain, diagonal → learned | Matched response | Recorded response |
|---|---:|---:|---:|---:|---:|
| UNC liver | 7.02 | 15.15 | 0.00898 → 0.00844 | 0.008 | −0.063 |
| Stanford murine | 218.21 | 266.13 | 0.02688 → 0.02643 | 0.220 | −0.134 |
| Waterloo muscle | 13.69 | 27.50 | 0.00463 → 0.00562 | 0.041 | −0.026 |

**Prior.** Hold out one entire file at a time within each dataset. At each of 39 sites, draw a three-band circular complex Gaussian reflectivity vector with covariance Q. Sites are independent. Propagate through the local Born operator, then add independent band-specific noise. Estimate Q by a complex Cholesky factor and noise variances by marginal likelihood on normalized, nominally focused training fields. The two controls keep fitted band powers and noise fixed. Diagonal deletes cross-band correlations. Locked imposes perfect in-phase correlation. Fold-averaged fitted coherence magnitudes are 0.964, 0.940 and 0.902. Fitted signal variances are small relative to noise.

**Prediction and information.** The first two emissions set each test scale. Predict the other two by Gaussian conditioning. Log gains are relative to normalized white noise in nats per complex sample. Learned normalized mean squared errors are 1.0006, 1.0025 and 1.0004. We also evaluate a separate covariance Fisher calculation using two or all four emissions. For covariance K and phase Jacobian J, the proper complex Fisher matrix is Jᵀ 2[Re(K⁻¹ ⊙ Kᵀ) − I] J. Sum the regional contributions before eliminating the four shared delay coefficients. Report the mean speed diagonal in units of 10⁻⁶ s²/m². This is a marginal covariance model. The previous known-field calibration experiment used a different likelihood and signal scale.

**Response.** Apply phase rotations corresponding to ±5 m/s to the same fields, refit 24 speeds and the shared screen from a common nominal start, then divide the difference by 10 m/s. A value of one means full recovery. Use the existing 40 m/s and 10 ns regularization scales. The matched control uses 16 draws from each fitted prior, with the same noise realization in each pair. The recorded control uses all 336 regions across the 14 files. Its negative mean slopes indicate failed recovery. At ±40 m/s the slopes remain near zero. These are imposed linearized phase changes. No reference tissue speed enters the fit.

[Code](frequency_prior.py) · [Tests](test_frequency_prior.py) · [Complex priors, held-out gains, Fisher values and matched draws](results/continuous/frequency_prior.json)

Reuse the native field tiles and file list of the preceding information experiment.

```bash
OPENBLAS_NUM_THREADS=1 python frequency_prior.py
python -m unittest test_frequency_prior
```

## How much speed information survives unknown reflectivity?

**With four emissions, an unknown layer shared by three frequency bands preserves 1.22–1.68% of the speed information available with known scatterers.** Independent unconstrained coefficients per band absorb essentially the entire local phase perturbation in this model.

![Information remaining with two or four emissions and a local precision bound for four emissions](results/continuous/reflectivity_information.png)

| Four emissions | 10% calibration error | 30% error | 100% error | Unknown shared layer | SD bound, known → shared (m/s) |
|---|---:|---:|---:|---:|---:|
| UNC liver | 20.93% | 6.80% | 3.03% | 1.64% | 0.113 → 0.935 |
| Stanford murine | 22.43% | 6.20% | 2.24% | 1.68% | 0.075 → 0.621 |
| Waterloo muscle | 22.47% | 7.06% | 2.80% | 1.22% | 0.227 → 2.741 |

**Controlled experiment.** Reuse the geometry, bands and pulse model of the 14 recordings. Generate 12 independent scenes per file, each with 24 regions, 8 receivers and 39 unit-variance circular complex Gaussian reflectors per region. The same reflectors generate all three bands. Additive noise has complex RMS 0.1 relative to nominal unit signal RMS. This calculation uses synthetic fields on measured geometries. The known-reflectivity case assumes exact external calibration.

**Information calculation.** Keep the preceding linearized, fixed-echo-time phase model. For each region use the complex Jacobian J of its effective speed and the four shared delay coefficients. An independent measurement of the complex coefficients with error RMS τ gives the effective Fisher matrix 2 Re[Jᴴ (0.01 I + τ² M Mᴴ)⁻¹ J] after eliminating local reflectivity, where M is the focused Born operator. Percentages in the column headings refer to τ relative to unit coefficient RMS. The unconstrained limit projects out the column space of M (relative singular-value threshold 1e−10). Free bands use three independent coefficient vectors. Sum the regional contributions before eliminating the shared delay screen. There is no speed prior.

**Interpretation.** Cells average the trace ratio to known reflectivity at the same emission count. The last column reports the median of file-level median local Cramér–Rao standard deviation bounds. With only two emissions, unknown shared layers retain 0.36%, 0.56% and 0.60%, with bounds of 2.69, 1.48 and 6.24 m/s. All shared-layer fits retain full local rank. None of the free-band fits does. In the latter model each band has 39 complex coefficients for at most 32 complex observations. These limits depend on the scattering basis, noise and linearization. They cannot establish absolute accuracy on measured echoes.

[Code](reflectivity_information.py) · [Tests](test_reflectivity_information.py) · [Information ratios, ranks and precision bounds](results/continuous/reflectivity_information.json)

Use the native field tiles and file list of the preceding complex likelihood experiment.

```bash
OPENBLAS_NUM_THREADS=1 python reflectivity_information.py
python -m unittest test_reflectivity_information
```

## Do complex echoes identify a speed error after integrating out reflectivity?

**Stanford shows the strongest predictive signal. Almost all of it is present with the propagation model fixed.** We held out two emissions in 336 regions from 14 recordings and scored both amplitude and phase. A covariance learned from other recordings beats the scatterer model in each dataset.

![Complex predictive gains, conditional mean errors and sensitivity to the structured covariance fraction](results/continuous/complex_screen.png)

| Mean log gain in nats per complex sample | Born, joint | Empirical, joint | Hybrid, fixed | Hybrid, joint | Hybrid joint NMSE |
|---|---:|---:|---:|---:|---:|
| UNC liver (8 files) | −0.01532 | 0.01000 | 0.00289 | 0.00300 | 1.0030 |
| Stanford murine (3) | −0.02023 | 0.21679 | 0.14314 | 0.14714 | 0.9646 |
| Waterloo muscle (3) | −0.01436 | 0.01355 | 0.00549 | 0.00516 | 0.9927 |

**Generative likelihood.** At each of three frequencies, integrate independent circular complex Gaussian scatterers through the local Born operator M. Mix the resulting covariance M Mᴴ with white noise. The empirical alternative uses a geometry-weighted second moment of focused echoes from other files in the same dataset. The hybrid gives these two independent components equal weight. The structured fraction is 0.10 here. At 0.40, hybrid log gains become negative for UNC and Waterloo. The table uses normalized white complex noise as reference. The earlier phase-only score uses different units and a different reference.

**Prediction.** Scale each region and band using only the two observed emissions. Fit 24 local effective speeds and a four-coefficient centred receive delay screen shared across regions by regularized likelihood. Prior scales are 40 m/s and 10 ns. Use a linearized travel-time phase with fixed central echo time. Score the remaining two emissions at eight receivers using the conditional Gaussian mean and Schur complement. Removing cross-emission conditioning while retaining the marginal covariance gives hybrid gains of 0.00596, 0.09161 and −0.00136. Conditioning helps most at Stanford.

**Recovery control.** Impose the model's phase rotations for −40 and +40 m/s on the recorded fields and refit. Relative to the unmodified hybrid fit, mean inferred shifts are (+0.70, −0.74) m/s for UNC, (−1.34, +2.19) for Stanford and (+2.16, +0.56) for Waterloo. This is a linearized perturbation test. Even here the inferred response is far too small to support absolute speed estimates.

[Code](complex_screen.py) · [Tests](test_complex_screen.py) · [File-level fits and held-out scores](results/continuous/complex_screen.json)

Reuse the native field tiles and file list of the local spectrum experiment.

```bash
OPENBLAS_NUM_THREADS=1 python complex_screen.py
python -m unittest test_complex_screen
```

## Can a shared receive delay be separated from sound speed?

**Reusing a physical receiver across regions breaks a local ambiguity.** In all 14 files, the linearized phase model distinguishes 24 effective speed perturbations from a shared delay per channel, up to a common delay offset. The experimental likelihood still predicts held-out phases less accurately than a uniform density.

![Information after removing delay directions, simulated speed errors and log gain on measured emissions](results/continuous/shared_screen.png)

| Adjacent receivers | Active channels | Smooth information retained | Per-channel retention | Simulated RMSE without / with smooth fit (m/s) | Joint RF gain (nats/edge) |
|---|---:|---:|---:|---:|---:|
| UNC | 43 | 93.5% | 75.5% | 3.87 / 1.93 | −0.00756 |
| Stanford | 77 | 94.3% | 55.9% | 6.12 / 1.29 | −0.00734 |
| Waterloo | 59 | 94.1% | 63.6% | 6.03 / 1.61 | −0.00797 |

**Geometry and rank.** Match physical receiver coordinates across six lateral sites and four depths in each acquisition. At 1540 m/s the phase Jacobian has a separate speed column per region and delay columns proportional to frequency times receiver incidence. Compare a shared degree-four Chebyshev screen (four centred terms), an unrestricted shared delay per channel and independent delays within every region. For both receiver paths below, joint ranks are 28 for the smooth screen and 24 + channels − 1 for the channel model. Only differences of delays are observed. This is a local rank test on effective path speeds, with no guarantee of uniqueness under phase wrapping.

**Information.** Weight by the previous fitted circular model, normalize each speed column and project out the delay subspace. The table averages the resulting information eigenvalues. The weakest direction retains only 27–32% on average by dataset for the adjacent smooth fit. Independent local delays remove all speed information. The JSON includes full spectra for adjacent and wide paths.

**Matched simulation.** Use 128 draws per geometry with known unwrapped linear phase increments, speed perturbations of 25 m/s RMS, a 10 ns RMS smooth screen and 0.10 rad independent Gaussian noise. With an extra 5 ns channel disturbance the smooth fit degrades to 4.25, 3.92 and 4.29 m/s. The unrestricted shared model gives 2.04, 1.59 and 1.85 m/s. These are controlled synthetic errors on measured geometries.

**Recorded RF.** Fit a regularized circular model on two emissions with Gaussian scales of 40 m/s per region and 10 ns per screen coefficient. Score the other two. The joint fit improves on fixed geometry for UNC and Stanford with adjacent receivers, but loses on Waterloo. A further two-fold test holds out alternate lateral sites as well. There the fitted screen transfers to new sites and the local speed remains at its prior mean. Joint gains are −0.00781, −0.00917 and −0.00718 nats per edge versus uniform. These results support sharing delays in a better scattering model. They do not validate absolute speed maps.

[Code](shared_screen.py) · [Tests](test_shared_screen.py) · [Ranks, spectra and transfer scores](results/continuous/shared_screen.json)

Reuse the same native field tiles and local spectrum file list.

```bash
OPENBLAS_NUM_THREADS=1 python shared_screen.py
python -m unittest test_shared_screen
```

## Do phase differences between receivers constrain sound speed?

**Wider receiver spacing increases model Fisher information at all 12 dataset–depth combinations. The fitted phase distributions lose to a uniform forecast on held-out emissions.** These conditional information values would overstate what we can infer from the recordings.

![Information, held-out phase likelihood and imposed speed shifts across three datasets](results/continuous/phase_information.png)

| Receiver path | Mean Fisher information (s/m)² | Log gain at 1540 m/s | Log gain after speed fit | Shift RMSE (m/s) |
|---|---:|---:|---:|---:|
| Adjacent | 0.00228 | −0.00804 | −0.00784 | 64.7 |
| Wide | 0.00648 | −0.01250 | −0.00960 | 77.6 |

Each dataset and depth has equal weight. Gains are nats per phase difference relative to a uniform density. Shift RMSE uses the square root of the average squared error over both signs, files within dataset, depths and datasets.

**Likelihood.** On the same 336 regions from 14 UNC, Stanford and Waterloo files, remove propagation at fixed central echo time. Discard amplitudes and take seven oriented phase differences along a spanning path through eight receivers. Use either indices 0–7 in order or 0,4,1,5,2,6,3,7. This removes common transmit phase and avoids redundant loops. Model each difference with a von Mises density. Estimate circular means and concentrations per depth, frequency and edge using the first two transmissions in other files from that dataset, shrinking the resultant with 24 uniform pseudo-observations.

**Information.** For phase derivative g with respect to speed, concentration κ and modified Bessel functions I, the independent-edge contribution at 1540 m/s is κ I₁(κ) g² / I₀(κ). Sum over six lateral regions, three bands, two emissions and seven edges. This assumes fixed fitted parameters and independence across measurements. Projecting out a linear delay slope in each region retains an average 92.6% of the information. With arbitrary receiver delays per region, the speed derivative lies entirely in their span and the efficient information vanishes. The tests verify this degeneracy and the circular score variance.

**Prediction.** Fit 1380–1660 m/s in 5 m/s steps on the first two transmissions of the held-out file. Score the remaining two. All 24 dataset–depth–path averages are negative at nominal and selected speeds. A post hoc model sharing circular parameters across bands and edges brings the selected mean gain to −0.000034 nats with 12/24 positive averages. It is close to uniform. Matched ±40 m/s phase injections probe relative sensitivity only. At 28 mm on Waterloo the adjacent and wide paths give shift errors of 3.5 and 118.5 m/s despite higher nominal information for the wide path. We do not use these likelihoods for absolute inversion.

[Code](phase_information.py) · [Tests](test_phase_information.py) · [Profiles, information and pooled controls](results/continuous/phase_information.json)

Reuse the field tiles and local spectrum file list below.

```bash
OPENBLAS_NUM_THREADS=1 python phase_information.py
python -m unittest test_phase_information
```

## Does shallow angular memory identify sound speed?

**The most predictive component at 12 mm is insensitive to an imposed speed shift.** Combining receivers restores some sensitivity, but the native estimates disagree with independent bulk measurements.

![Depth dependence, native prediction minima and recovered phase perturbations on Waterloo calf](results/continuous/depth_speed.png)

**Mechanism.** Reuse the separate-frequency predictor on 336 tiles in 14 files. Without refitting, keep only inputs from the target receiver or only other receivers. At 12 mm on Waterloo calf, normalized mean squared error (NMSE, 1 for a zero forecast) is 0.9424 in full, 0.9350 with the same receiver and 1.0075 with the others. Independent receiver phases shared across emissions give expected NMSE 0.9397. A common receive phase cancels between transmissions on the same channel. This makes prediction relatively insensitive to a receive delay error.

**Angular control.** Across all 31 native emissions, the modulus of the normalized inner product over eight focused receivers falls with depth for adjacent angles. At 8° separation it stays close to the deep value. This links the shallow gain to short-range angular coherence. It does not isolate a unique scattering mechanism.

| Depth (mm) | Coherence 1° | Coherence 8° | Full NMSE | Shift RMSE (m/s) |
|---|---:|---:|---:|---:|
| 12 | 0.550 | 0.351 | 0.9424 | 15.8 |
| 20 | 0.434 | 0.333 | 1.0006 | 120.8 |
| 28 | 0.406 | 0.340 | 0.9919 | 73.7 |
| 36 | 0.367 | 0.327 | 0.9962 | 100.4 |

**Speed test.** Keep RF windows and steering slowness fixed. Scan 1380–1660 m/s in 5 m/s steps, rescaling depth to preserve the central echo time. Select on the first hidden emission averaged over six lateral positions per file and depth. Evaluate on the second. Impose ±40 m/s via relative phase delays and compare the optimum with its unperturbed value. This tests the assumed phase model on recorded signals. It does not simulate a new medium.

At 12 mm all three same-receiver optima stay at the search boundaries. Full estimates shift by (−50, +5), (−35, +35) and (−30, +35) m/s. Native minima are 1655, 1470 and 1435 m/s for W10, W13 and W15, versus bulk references of 1568, 1583 and 1577 m/s. These references average different paths. Second-target NMSE moves only from 0.9578 to 0.9558. On UNC at 12 mm the comparison of lateral averages gives 101.3 m/s RMSE against the harmonic reference versus 120.5 for fixed 1540, with deterioration at greater depths. The evidence supports a relative perturbation check only.

[Implementation](depth_speed.py) · [Tests](test_depth_speed.py) · [Per-file curves and controls](results/continuous/depth_speed.json)

Reuse the field tiles, native Waterloo RF cache and local spectrum results below.

```bash
OPENBLAS_NUM_THREADS=1 python depth_speed.py
python -m unittest test_depth_speed
```

## Does local spectral covariance predict hidden transmissions?

**Learning correlations between frequencies gives no consistent advantage.** The strongest prediction occurs in superficial Waterloo muscle when the estimator treats frequency bands separately. We stop before inversion.

![File-held-out transmission prediction at four depths with nested regularization](results/continuous/local_spectrum.png)

| Dataset | Local reflectivity, fixed loading | Tuned | Pooled | Separate | Joint |
|---|---:|---:|---:|---:|---:|
| UNC liver simulations | 1.5737 | 1.0001 | 1.0000 | 0.9999 | 1.0002 |
| Stanford phantoms | 1.5276 | 1.0000 | 0.9967 | 0.9927 | 1.0076 |
| Waterloo calf | 1.6594 | 1.0005 | 0.9953 | 0.9828 | 0.9957 |

Each number is mean normalized squared error (NMSE) over regions. Predicting zero gives one. Each of 14 files supplies six lateral positions at 12, 20, 28 and 36 mm. Only the first two of four emissions per test region set band scales and condition predictions of the remaining two. The entire test file is excluded from fitting and hyperparameter selection.

**Reflectivity.** Fit a complex 3 × 3 correlation on the 13 × 3 scatterer grid by weighting covariance moments from other files. Gaussian distances use 8 mm in depth, 6 mm laterally, 0.1 in the surface normal and 0.08 RMS in transmit and receive direction cosines. At loading 0.12 the local results barely differ from the global fit below. Tuned chooses the loading by internal leave-one-file-out prediction on the remaining files. The grid includes 0.12, 1, 10, 100 and a zero prediction. In 12 of 14 folds the physical model selects zero.

**Channel controls.** Remove nominal propagation phase, then estimate complex echo second moments using all four emissions from other files. Pooled averages regions equally within each frequency, Separate uses the geometry weights within each frequency, and Joint also includes cross-frequency terms. All use the same nested loading search. These controls have more training information than the reflectivity fit. The Separate versus Joint contrast isolates the value of adding frequency coupling under this selection procedure.

**Depth check.** At 12 mm the separate-band Waterloo errors are 0.951, 0.943 and 0.933. The pooled mean over the three deeper planes is near one. With three muscle files and three phantom files, this exploratory result does not establish local sound-speed sensitivity.

[Estimator](local_spectrum.py) · [Checks](test_local_spectrum.py) · [Validation losses, local fits and per-region errors](results/continuous/local_spectrum.json)

With the field files prepared as below, run

```bash
OPENBLAS_NUM_THREADS=1 python local_spectrum.py
python -m unittest test_local_spectrum
```

## Do learned frequency correlations help recover propagation delays?

**The fit recovers a known spectral correlation on matched controls. On native data it stays close to the independent-band model.** The delay estimates below use injected changes with a known baseline. The separate prediction test uses untouched native transmissions.

![Learned correlation magnitudes, prediction of held-out emissions and error on injected off-grid changes](results/continuous/spectral_prior.png)

| Group | Mean fitted magnitudes, low–mid / low–high / mid–high | Held-out NMSE, independent / learned | Off-grid delay RMSE, independent / learned (ns) |
|---|---:|---:|---:|
| UNC simulations | 0.020 / 0.025 / 0.019 | 1.5740 / 1.5743 | 0.1529 / 0.1529 |
| Stanford phantoms | 0.054 / 0.053 / 0.084 | 1.5287 / 1.5274 | 0.5309 / 0.5293 |
| Waterloo calf | 0.060 / 0.069 / 0.037 | 1.6621 / 1.6615 | 0.0407 / 0.0407 |

**Cross-fitting.** We model a 13×3 grid of complex scatterers with a common Hermitian 3×3 correlation matrix Q across frequencies. The echo covariance block between bands i and j equals Qᵢⱼ Aᵢ Aⱼᴴ. We estimate the complex entries by least squares on empirical covariance blocks using the first two transmissions of other files in the same dataset. We symmetrize, floor eigenvalues at 0.01 and normalize the diagonal to one. Each band is scaled with its two observed transmissions. Gaussian conditioning predicts the other two, with noise variance 0.12. All group means exceed the zero predictor's NMSE of one, including the fully shared model (1.312, 1.355 and 1.392). Weak fitted dependence may reflect model mismatch or phase cancellation across files.

**Positive control.** The imposed correlation is 0.73 per frequency step with a phase increment of 0.45 radians. The fitted adjacent magnitudes are 0.695–0.730, with 0.528–0.534 between the outer bands. These controls use eight independent realizations per training tile and the same grid as the fit.

**Differential test.** On each of 336 tiles we inject a known angular ripple of signed amplitude ±2 ns, random reflectivity changes at nominal 10% RMS and 1% noise. We use 16 realizations, both on the grid and with 72 off-grid scatterers. A generalized least-squares estimator removes band gains and focus translations while weighting by the modeled scattering covariance. Matched uses correlations learned from the positive controls. It reduces on-grid delay RMSE on Stanford from 0.160 to 0.136 ns but increases it from 0.531 to 0.557 ns off grid. The JSON also includes independent off-grid changes and the known correlation. This comparison tests a specific perturbation direction, without estimating absolute tissue speed.

[Fit and inversion](spectral_prior.py) · [Covariance and projection checks](test_spectral_prior.py) · [Per-file correlations and tile errors](results/continuous/spectral_prior.json)

With the field tiles prepared by the pulse experiment below, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python spectral_prior.py
python -m unittest test_spectral_prior
```

## Which propagation delays can reflectivity mimic?

**Rapid angular phase variations are the most distinguishable of the four modes tested.** This result depends strongly on the allowed scattering model. It does not identify a local sound-speed map.

![Delay energy remaining after nuisance projection, sensitivity to model choice and injected delay recovery](results/continuous/delay_modes.png)

| Remaining ripple energy | One band | Two transmissions | Four transmissions | Independent bands | Denser layer |
|---|---:|---:|---:|---:|---:|
| UNC simulations | 0.0% | 3.8% | 29.7% | 0.03% | 0.8% |
| Stanford phantoms | 0.0% | 4.2% | 41.5% | 0.0% | 0.0% |
| Waterloo calf | 0.8% | 8.7% | 49.2% | 1.2% | 3.9% |

**Local diagnostic.** We reuse 336 native RF tiles from 14 files. Each tile contains eight receivers, four transmissions and three frequency bins. For a delay pattern D, the complex first-order change in the observed matrix Y is J = −2πif Y D. We project J away from changes described by a 13×3 grid of complex scatterers shared across frequencies, a complex gain per band and the two phase derivatives of translating the focus. The percentage is the squared residual norm divided by the squared norm of J. We use a complex nuisance span, which also allows complex multiples of the translation derivatives. We retain singular values above one millionth of the largest at each projection stage.

**Modes.** A constant delay lies in the band gains. A linear tilt is indistinguishable from lateral translation by construction. The sum of squared transmit and receive direction sines retains at most 0.011% on average after including translation, versus 40–44% without it. The ripple sums sin(5πs) over the two direction sines s. All nonconstant patterns are centered and scaled to unit RMS. The table changes one condition at a time around four transmissions and three shared bands. Independent coefficients per frequency or a 17×7 grid consume nearly the whole observation space. The 13×3 model itself leaves 59–60% of the original field energy unexplained. Some residual sensitivity can reflect model mismatch.

**Paired injection check.** We add a 2 ns RMS ripple and/or a random field from 72 off-grid scatterers at 10% RMS, plus 1% complex noise. We fit the ripple amplitude to the difference from a known baseline after projection. With both changes present, RMSE is 0.49 ns on UNC, 0.80 ns on Stanford and 0.17 ns on Waterloo, compared with 0.062, 0.093 and 0.034 ns for delay and noise alone. Each tile uses 16 realizations. We omit amplitude fitting in saturated designs where the residual direction can vanish. These perturbations are synthetic. The test assumes a known mode and a paired reference.

[Projection and injections](delay_modes.py) · [Gauge and projection tests](test_delay_modes.py) · [Ranks and errors by file](results/continuous/delay_modes.json)

Use the native RF cache below. The first command prepares the field tiles and can be skipped when they already exist.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python pulse_field.py
python delay_modes.py
python -m unittest test_delay_modes
```

## Does a better angular prediction identify sound speed?

**The score responds to injected phase errors. On UNC-liver it fails to recover spatial variations.** The experimental prediction gains below do not establish that the fitted speeds are physically correct.

![Injected phase controls, UNC path speeds and prediction of a second emission](results/continuous/angular_speed.png)

| Second emission, mean NMSE ↓ | Fixed 1540 m/s | Per tile | One speed per file |
|---|---:|---:|---:|
| UNC-liver, 8 simulations | 0.91468 | 0.91481 | 0.91401 |
| Stanford, 3 phantoms | 0.45935 | 0.43271 | 0.43523 |
| Waterloo, 3 calf scans | 0.53280 | 0.52265 | 0.52521 |

**Masked prediction.** On each of 24 tiles per file we keep the 4 µs windows, angular interpolation and receiver support fixed. We scan 1380–1660 m/s by 5 m/s, scaling depth with speed to preserve nominal axial echo time. We change transmit and receive phases at three frequencies, holding plane-wave steering slowness fixed. This is a local phase approximation. For each target, frequency and spacing, two neighbors at offsets ±1 or ±3 predict the complex field after shifting the receive direction. We normalize by source power at 1540 and fit complex ridge coefficients and residual variance on the other files of that dataset at 1540.

We minimize the mean of log variance plus squared residual energy divided by variance for the central transmission. This is a composite Gaussian score with overlapping inputs. The table scores a second transmission two positions away at the selected speed. Neither target is its own or the other's input at that tile. Some sources are shared and nearby tiles can overlap. The grid optimum is an apparent path speed, with no calibrated uncertainty.

**Identifiability check.** Matched random angular fields with imposed phase shifts at 1440, 1540 and 1620 m/s yield tile RMSEs of 5.3, 6.2 and 6.4 m/s. These controls use the same delay law as the inversion. Against the UNC harmonic path references, RMSE rises from 103.55 m/s at fixed 1540 to 105.57 with one estimate per file and 143.73 per tile. After subtracting each file's mean error, the tile RMSE is 89.27 versus 18.15 m/s for a constant. The tile optimum hits a grid limit in 28% of UNC tiles. With only ±3 neighbors the file-level RMSE falls to 62.15 m/s, while the tile error remains 117.56. Two of three Stanford file optima hit 1660. Waterloo has bulk transmission measurements only.

[Likelihood and controls](angular_speed.py) · [Tests](test_angular_speed.py) · [Scores, speeds and references](results/continuous/angular_speed.json)

With the same native RF cache as below, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python angular_speed.py
python -m unittest test_angular_speed
```

## Which neighboring transmissions predict a missing echo?

**Matching the receive direction to the change in transmit angle makes neighboring echoes predictive.** On Stanford phantoms the mean held-out error at the closest spacing falls from 0.851 to 0.346. In Waterloo calf scans, direction-specific calibration matters as well.

![Complex coherence and leave-one-file-out prediction across angular separations](results/continuous/angular_memory.png)

| Dataset and nearest spacing | Same receiver | Opposite shift | One shifted source | Two shifted sources | Shift per target |
|---|---:|---:|---:|---:|---:|
| UNC-liver simulations, 1.41° | 0.990 | 1.001 | 0.911 | 0.842 | 0.843 |
| Stanford phantoms, 0.56° | 0.851 | 0.982 | 0.475 | 0.346 | 0.346 |
| Waterloo calf, 1° | 0.999 | 1.000 | 0.886 | 0.858 | 0.426 |

**Measurement.** We focus the first RF frame at 24 locations per file and 1540 m/s using a 4 µs Hann gate and three frequency bins. For each of three target transmissions around the local normal, we take the two surrounding transmissions at offsets 1, 2, 3, 4, 6 or 8. These are element offsets on UNC and Stanford, and degree offsets after sorting Waterloo angles. The x axis shows the mean angular separation. Actual angles in synthetic aperture vary with depth. We restrict target receive direction sines to ±0.32, exclude direct reciprocal copies and keep common valid receivers across shift controls at each spacing.

**Angular memory.** For a target and source with transmit direction sines t and u, we evaluate the focused source at receive sine r + t − u to preserve the sum of transverse wave vectors. We linearly interpolate complex fields. Opposite reverses this shift. The top row plots the magnitude of the normalized complex inner product pooled across locations and targets, averaged over bands, sides and files. At the nearest spacing Same to Shift increases from 0.086 to 0.297 in UNC, 0.324 to 0.742 in Stanford and 0.058 to 0.333 in Waterloo.

**Transfer.** We fit complex linear weights per frequency and spacing using the other files in each dataset. Target energy normalizes each training tile and the test loss. Test targets never enter the fitted weights or input fields for their own prediction. The table shows mean normalized squared error, where zero prediction gives one. These target and aperture choices differ from the earlier wide-layer experiment. Only comparisons within this table use matched targets.

**Sensitivity to direction.** Pooling all target angles gives Waterloo errors of 0.858, 0.961 and 0.784 at 1°, 2° and 3°. Fitting each target separately gives 0.426, 0.616 and 0.655. We added this comparison after inspecting the pooled result. At 1° all three Waterloo files favor this finer calibration. The files are few and this finding needs independent replication. Stanford also varies considerably, with errors of 0.796, 0.114 and 0.127 at the nearest spacing with shared weights.

**Isolated target check.** Restricting calibration and scoring to the 0° target in Waterloo and using only the −1° and +1° emissions gives NMSE 0.424, versus 0.995 at unchanged receive positions. At the nearest spacing, predictions with separate weights retain 16.1%, 66.1% and 57.7% of target power on average in UNC, Stanford and Waterloo. All tests fix the speed at 1540 m/s. Predicting an echo does not demonstrate sensitivity to local sound speed.

[Measurement and cross-validation](angular_memory.py) · [Phase and complex prediction checks](test_angular_memory.py) · [Results by file and angle](results/continuous/angular_memory.json)

After preparing the native Open-H-RF cache below, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python angular_memory.py
python -m unittest test_angular_memory
```

## Can a transmit calibration transfer to another file?

**The fit recovers injected delays within 2 ns. On native RF it mostly attenuates the predictions.** With gain and delay correction, mean predicted power stays below 1% of target power in each dataset. A near-unit error by itself is weak evidence for a useful propagation model.

![Effective transmit calibration in matched controls and held-out RF files](results/continuous/tx_response.png)

| Test NMSE | Matched control | UNC simulations | Stanford phantoms | Waterloo calf |
|---|---:|---:|---:|---:|
| Wide layer | 1.1348 | 1.2707 | 1.1075 | 1.5166 |
| Gain only | 0.9609 | 0.9998 | 0.9969 | 0.9990 |
| Delay only | 0.7733 | 1.2697 | 1.1085 | 1.4958 |
| Gain and delay | 0.7665 | 0.9999 | 0.9979 | 1.0015 |
| Complex gain per frequency | 0.7674 | 0.9996 | 0.9955 | 1.0053 |
| Neighbor with gain and delay | 0.9642 | 1.0005 | 1.0011 | 1.0003 |
| Predict zero | 1 | 1 | 1 | 1 |

**Protocol.** We retain all 336 tiles and the previous wide layer at 1540 m/s, with relative noise variance 0.12. We predict two held-out transmissions from two inputs at eight receivers and three frequencies. For each dataset we leave out a whole file. All other files in that group supply input and target examples for the fit. We estimate a nonnegative gain and a delay between −150 and +150 ns in 1 ns steps per output slot, shared over receivers and tiles. Each tile contributes equally to normalized error. This effective transfer function can absorb model mismatch and does not identify a physical probe response.

**Checks.** In a matched simulation we multiply the two targets by gains 0.80 and 1.15 and apply delays +60 and −40 ns. The estimated gains average 0.798 and 1.120. Delay alone already recovers most of the gain in prediction. Neighbor shifts the corresponding input echo by the geometric delay at the tile center. NeighborFit calibrates this baseline in the same way. Panel C gives the real normalized inner product, first across all target values in each file and then averaged across files.

**Native RF.** Delay alone leaves the errors above one. Adding gain reduces predicted power to 0.123%, 0.641% and 0.960% of target power in UNC, Stanford and Waterloo. The gain-only control matches or improves the mean NMSE in all groups. The original wide-layer errors reproduce tile by tile. These results motivate measuring coherence versus transmit separation before attempting another inversion for local sound speed.

[Cross-file fit](tx_response.py) · [Known delays and held-file checks](test_tx_response.py) · [Fold parameters and tile errors](results/continuous/tx_response.json)

Use the native cache described below. Running the previous pulse experiment creates the field files.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python pulse_field.py
python tx_response.py
python -m unittest test_tx_response
```

## Can a spatial scattering layer and finite pulses predict unseen echoes?

**A two-dimensional layer reduces error in off-grid simulations. It does not consistently improve prediction on native RF.** At fixed relative noise variance 0.12, a wider layer improves the Stanford phantom mean. All native group means remain above the error of predicting zero.

![Off-grid simulation and held-out native transmission error and correlation](results/continuous/pulse_field.png)

| Test NMSE | Off-grid | UNC | Stanford | Waterloo |
|---|---:|---:|---:|---:|
| 9 points on a line | 0.7877 | 1.1790 | 1.1779 | 1.2329 |
| 41 points on a line | 0.6896 | 1.2928 | 1.4451 | 1.3258 |
| 41 × 33 layer, impulse | 0.1184 | 1.6300 | 1.6128 | 1.7381 |
| Layer, one cycle | 0.1212 | 1.6061 | 1.5810 | 1.7032 |
| Layer, three cycles | 0.2110 | 1.4333 | 1.2815 | 1.4168 |
| Wider layer, one cycle | 0.7288 | 1.2707 | 1.1075 | 1.5166 |
| Select geometry and pulse | 0.1199 | 1.2707 | 1.1075 | 1.5166 |
| Also select noise | 0.1059 | 1.0874 | 1.0023 | 1.0019 |

**Forward model.** The line and layer share a lateral half-width of 6% of depth, extended to 22% for Wide. The layer spans ±1.4 mm axially. For each scatterer and transmit–receive pair we propagate the pulse at 1540 m/s and integrate its complex spectrum in a continuous 4 µs Hann gate around the nominal arrival. The Gaussian envelope width at half maximum is one or three cycles of the central bin. These are candidate responses without instrument calibration. Relative to the earlier model the gate is explicit for the layer. The nine-point line reproduces the previous narrow operator.

**Validation.** Proper complex Gaussian reflectivity is integrated analytically. Two emissions determine the conditional mean of two disjoint emissions at eight receivers and three frequencies. We select geometry and pulse per file by marginal likelihood on the two inputs only, profiling tile power. Noise selection additionally searches 0.01, 0.12, 1, 10 and 100. We simulate 768 continuously positioned scatterers per tile with a 1.5-cycle pulse, noise variance 0.01 and all 14 acquisition geometries. This control shares the single-scattering physics with the estimator.

**Native RF.** The same 336 tiles comprise eight UNC-liver simulations, three Stanford-murine phantoms and three Waterloo-muscle calf scans. Fixed-noise selection picks Wide in all files. With noise selection, mean predicted power relative to held-out power falls to 9.76%, 0.095% and 0.309%, respectively. Panel C reports the real part of the normalized complex inner product, averaged over files. Near-zero predictions can give NMSE near one even when their phase is uninformative. We keep sound speed fixed throughout.

[Forward model](pulse_field.py) · [Pulse and operator checks](test_pulse_field.py) · [Per-tile errors and selections](results/continuous/pulse_field.json)

After preparing the native RF files below, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pulse_field.py
python -m unittest test_pulse_field
```

## Can partially correlated reflectivity prevent spurious delays?

**The main gain in native RF prediction comes from shrinking the signal toward zero.** On 13 of 14 files the marginal likelihood chooses the largest noise level. The fitted correlation is difficult to interpret when so little coherent power remains.

![Controlled and native transmission errors, with selected inter-band correlations](results/continuous/marginal_bands.png)

| Native test NMSE | Selected noise | + delays | Fixed noise | + delays |
|---|---:|---:|---:|---:|
| UNC-liver | 0.99992 | 0.99991 | 1.1791 | 1.3148 |
| Stanford-murine | 1.00084 | 1.00089 | 1.1755 | 1.3231 |
| Waterloo-muscle | 1.01119 | 1.01337 | 1.2743 | 1.4105 |

**Model.** Each of nine independent complex scatterers has three frequency coefficients with unit variance and common pairwise correlation r. Gaussian integration gives the observation covariance in bands i,j as Aᵢ Aⱼ* times 1 on diagonal blocks and r elsewhere, plus white noise on the diagonal. We normalize band amplitudes using the two training transmissions, fix instrumental phases to zero and profile one power scale per tile. Before fitting delays we select r from 0, 0.25, 0.5, 0.75, 1 and relative noise variance from 0.01, 0.12, 1, 10, 100 by file-level marginal likelihood. A second analysis fixes noise at 0.12. We optimize centered relative receiver delays with a 25 ns Gaussian penalty, then predict the two unseen transmissions by Gaussian conditioning.

**Matched simulations.** Across 14 geometries we set the true correlation to 0.55. With no delays all files select 0.5. With 18 ns RMS injected delays the selected model improves test NMSE from 0.2290 to 0.0650 after delay estimation. The controls below fix noise at 0.12 for every model. Entries are mean delay RMSE in ns.

| True correlation / delay RMS | Independent | Fully shared | Selected correlation |
|---|---:|---:|---:|
| 0 / 0 ns | 2.52 | 16.58 | 2.52 |
| 0.55 / 0 ns | 2.52 | 9.27 | 2.67 |
| 0.55 / 18 ns | 2.81 | 10.16 | 3.20 |

**Limits.** Allowing decorrelation helps compared with forced sharing. Independent reflectivity gives the lowest delay error in the partial-correlation control. In the 336 native tiles (eight UNC simulations, three Stanford phantoms, three Waterloo calf scans), average predicted-to-measured power after fitting delays is 0.053%, 0.022% and 1.194%, respectively. Zero prediction gives NMSE one. The fitted delays cannot yet support local speed inversion. All geometries use 1540 m/s.

[Marginal likelihood and controls](marginal_bands.py) · [Gradient and split tests](test_marginal_bands.py) · [File-level results](results/continuous/marginal_bands.json)

After preparing native RF as below, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python marginal_bands.py
python -m unittest test_marginal_bands
```

## Can frequency and aperture separate three sources of error?

**Changing reflectivity across frequency can mimic an aberration.** With zero imposed delay, the fitted RMS delay averages 2.18 ns for shared scatterers and 26.32 ns for independent reflectivities across bands. Adding delays worsens held-out predictions in all 14 native RF files.

![Training and test spectral errors, with per-file changes from fitting a receive delay](results/continuous/cross_band.png)

| NMSE on two unseen transmissions | Matched simulation | UNC-liver | Stanford phantoms | Waterloo muscle |
|---|---:|---:|---:|---:|
| Independent reflectivity per band | 0.2204 | 1.5577 | 1.5609 | 1.5844 |
| Shared reflectivity | 0.3024 | 1.1790 | 1.1779 | 1.2329 |
| Shared plus response | 0.2020 | 1.3009 | 1.3471 | 1.2778 |
| Response and relative delays | 0.0249 | 1.4857 | 1.4873 | 1.5004 |
| Response and frequency-flat phases | 0.0298 | 1.4849 | 1.4876 | 1.4788 |

**Forward model.** At a fixed 1540 m/s, each tile has nine complex reflectivities across a lateral half-width of 6% of depth. We predict three frequency bins across eight receivers. A common complex response per file multiplies the scattered field in each band. Each receiver has a tile-specific relative delay that applies to every transmission. We alternate ridge inversion (penalty 0.12), response fitting and damped phase updates for 16 iterations. A frequency-flat receiver phase is a control.

**Identifiability.** A global complex scale can move between response and reflectivity. A common delay can be absorbed into the spectral phase. We set the middle-bin response to one and center delays in each tile. These conventions fix the scale and time origin but cannot recover absolute instrument calibration.

**Held-out test.** In each of 336 tiles we fit two transmissions and predict two others. Synthetic aperture uses disjoint transmit and receive index pools to prevent reciprocal leakage. Waterloo uses alternating angles within the four nearest to zero. Normalization uses only training echoes. Each file contributes 24 equally weighted tiles. The native set contains eight UNC simulations, three Stanford phantoms and three Waterloo calf scans. The earlier receiver holdout remains a separate benchmark.

**Controls.** On matched simulations using the 14 native geometries and an 18 ns RMS screen, the mean file-level delay RMSE is 2.66 ns. Mean relative errors are 0.79% for the response and 17.51% for reflectivity. In the zero-delay control with independent reflectivities, imposing a shared map and fitting delays gives test NMSE 0.637 versus 0.039 with independent maps. The 36–58 ns fitted in the native groups cannot be attributed uniquely to propagation. All native group means exceed the zero prediction error of one. No local speed reconstruction is claimed.

[Model and controls](cross_band.py) · [Per-file errors and fitted responses](results/continuous/cross_band.json)

After preparing the native RF files as below, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python cross_band.py
```

## Can a timing correction explain the RF residuals?

**A single delay does not consistently improve prediction.** A signed amplitude nearly matches the joint timing fit on the Stanford phantoms. A lateral delay ramp helps on average in Waterloo muscle but loses its calibration gain on Stanford. The surviving signal is weak.

![Calibration and test errors, plus the effect of adding a delay in each file](results/continuous/residual_screen.png)

| Held-out spectral NMSE | UNC simulations | Stanford phantoms | Waterloo muscle |
|---|---:|---:|---:|
| Wide correlated model | 1.1982 | 1.2247 | 1.2058 |
| Amplitude only | 0.9998 | 1.0001 | 0.9935 |
| Delay only | 1.2104 | 1.0781 | 1.2405 |
| Amplitude and delay | 1.0015 | 0.9885 | 0.9971 |
| Add lateral delay ramp | 1.0008 | 1.0488 | 0.9884 |
| Signed amplitude only | 0.9997 | 0.9897 | 0.9935 |

**Split.** For each of 336 tiles in 14 files, predict the complex spectra from eight receivers, using the previous wide correlated model with delay uncertainty. We added four separate calibration receivers per tile. The four original test receivers remain untouched during fitting. An automatic check reproduces their original NMSE before calibration. We fit one correction per file across 24 tiles. Each tile gets equal weight after normalization by observed energy. These are within-file tests on disjoint channels.

**Residual model.** Multiply the prediction by a real gain times exp(−2πif(τ + bx)). Gain ranges from zero to two, delay from −120 to 120 ns in 5 ns steps, slope from −80 to 80 ns in 10 ns steps. The lateral coordinate is relative to the tile center in units of 0.47 times depth. A follow-up signed gain control allows values down to −2 at zero delay. A zero prediction scores one.

**Interpretation.** Raw predicted power relative to observed power averages 0.214, 0.146 and 0.296, while the corresponding normalized real cross terms are 0.008, −0.040 and 0.045 before doubling. Much of the apparent improvement comes from attenuating weakly aligned forecasts. Stanford S4 and S5 fit −80 and +90 ns, close to half a cycle at 5.94 MHz. A polarity ambiguity limits the interpretation of these delays. The ramp reduces calibration NMSE to 0.9617 on Stanford but increases test error above one. These diagnostics do not validate a spatial speed map.

[Residual analysis](residual_screen.py) · [Per-file parameters and tile errors](results/continuous/residual_screen.json)

After running the correlated benchmark below, use the same native RF cache and run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python residual_screen.py
```

## What if nearby scatterers and propagation errors are correlated?

**On 768 new simulations with a random receive delay field, speed RMSE falls from 43.07 to 27.28 m/s when both effects enter the likelihood.** Modeling delay alone reaches 30.41 m/s. Reflectivity correlation alone increases the error. The earlier matched simulation below used a different data generator.

![Speed errors in simulation and UNC, with prediction errors on held-out RF channels](results/continuous/correlated.png)

| Model | Simulated RMSE | Centered UNC RMSE | UNC NMSE | Stanford NMSE | Waterloo NMSE |
|---|---:|---:|---:|---:|---:|
| Independent | 43.07 | 79.23 | 1.372 | 1.626 | 1.229 |
| Correlation only | 48.84 | 85.73 | 1.409 | 1.469 | 1.315 |
| Delay only | 30.41 | 69.68 | 1.369 | 1.448 | 1.154 |
| Both | 27.28 | 71.35 | 1.664 | 1.526 | 1.370 |
| Both, wide | 57.96 | 60.37 | 1.198 | 1.225 | 1.206 |
| Mixture | 28.50 | 54.21 | 1.231 | 1.388 | 1.175 |

**Physical assumptions.** For the 41 scatterers in a tile, C is either identity or a Gaussian spatial covariance with a 0.15 mm correlation length. We use a receive delay field with 45 ns standard deviation and Gaussian correlation R over 1.5 mm. These are exploratory scales. At frequency f we multiply each entry of A C Aᴴ by exp[−(2πf × 45 ns)²(1 − R)] and add 0.25 I. This Gaussian approximation matches second moments. The synthetic echoes apply an explicit random delay shared across transmits and frequencies, whereas inference scores bins independently. The grid, noise floor and integration over signal scale follow the previous likelihood.

**Sensitivity.** The first four rows assume half-width 6% of nominal depth. Wide uses both effects at 24%. The mixture assigns equal prior mass to the eight combinations of width, correlation and delay. No test receiver or reference map sets these weights. Speed errors are in m/s. Removing each file's mean isolates spatial contrast in effective path speeds. The mixture reduces centered UNC error from 79.23 to 54.21 m/s, still well above 18.15 for a constant map. A single pooled speed gives 45.83 m/s absolute RMSE, versus 35.64 for the earlier wide independent model.

**Held-out receivers.** We retain 24 tiles per file across eight UNC-liver simulations, three Stanford-murine phantom scans and three Waterloo-muscle calf scans. NMSE of one corresponds to a zero prediction. The mixture improves on the narrow independent model in every group. Every group mean still exceeds one, including for the best individual setting. Calibration of propagation and scatterer statistics remains necessary before spatial inversion.

[Covariance and inference](correlated.py) · [Per-file results and mixture probabilities](results/continuous/correlated.json)

With the native RF cache below, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python correlated.py
```

## Can we separate sound speed from unknown reflectivity?

**In 768 matched simulations, integrating out reflectivity and signal power increases speed RMSE from 2.88 to 3.25 m/s. Assuming a fourfold wider scattering region raises it to 27.90 m/s.** On native RF, every tested group has higher mean prediction error than simply predicting zero.

![Simulation error, UNC path-speed errors and unseen receiver prediction on three RF datasets](results/continuous/speckle.png)

| Mean complex spectral NMSE ↓ | Narrow | Wide |
|---|---:|---:|
| Matched simulation with narrow scatterers | 0.292 | 0.788 |
| UNC-liver, 8 Fullwave simulations | 1.372 | 1.499 |
| Stanford-murine, 3 phantoms | 1.626 | 1.404 |
| Waterloo-muscle, 3 calves | 1.229 | 1.365 |

**Model.** At each of 24 tiles, four transmissions and eight observed receivers constrain 41 lateral scatterers. Four other receivers test predictions. The scattering half-width is 6% or 24% of nominal depth. For each of three Fourier bins in a fixed time window, complex Gaussian reflectivities are shared across channels. Integrating them gives covariance K = AAᴴ + 0.25 I up to scale, where A uses single-scattering phase delays. Integrating the scale with an inverse-scale prior gives a score of −log det K − n log(yᴴ K⁻¹ y / n). We sum over bins and weight 29 speeds uniformly from 1380 to 1660 m/s. A lone channel carries no phase information here. The informative part is cross-channel coherence.

**What transfers?** The matched controls use 32 continuous speeds per UNC 1001 geometry. On native UNC, we compare against effective path speeds. After removing each file's mean, local RMSE reaches 79.23 and 69.86 m/s versus 18.15 for a constant map. Pooling one speed per file yields absolute RMSE of 101.19 and 35.64 m/s. This sensitivity to width and the failed receiver predictions preclude a claim of local recovery. The spectral NMSE above and the time-domain errors below use different targets.

[Likelihood](speckle_model.py) · [RF windows](speckle_rf.py) · [Per-file estimates](results/continuous/speckle.json)

Prepare the native RF cache as below, then run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python speckle_rf.py
python speckle_report.py
```

## Can missing RF traces identify sound speed?

**Fitting travel times to withheld receivers hits a search boundary in seven of eight UNC-liver simulations.** The inferred speeds increase layer error. A learned interpolation filter predicts some signal in experimental data without estimating speed.

![Held-out RF errors, sensitivity to angular assumptions and layer errors](results/continuous/masked.png)

| Mean test NMSE ↓ | No shift | Delay at 1540 | Fitted delay | Learned filter |
|---|---:|---:|---:|---:|
| UNC-liver, 8 simulations | 1.230 | 1.210 | 1.207 | 0.994 |
| Stanford-murine, 3 phantoms | 1.027 | 1.114 | 1.097 | 0.870 |
| Waterloo-muscle, 3 calves | 1.008 | 1.252 | 1.243 | 0.788 |

**Receiver split.** In each block of eight elements, channels 0, 1, 4 and 5 provide input, 2 and 3 select parameters, and 6 and 7 score predictions. For synthetic aperture scans we restrict transmitters to input indices to avoid using reciprocal test pairs. We use five nearby transmissions or five near-normal plane waves, the 24 previous tiles and the 2–10 MHz band for Waterloo. NMSE divides squared error by measured energy per tile, then averages over tiles and files. Predicting zero gives 1.

**Models.** We interpolate the four nearest input traces with cubic time shifts at 57 speeds from 1380 to 1660 m/s. All trial speeds predict the same real RF samples in windows of about 2.4 µs. Ridge regression on the same four traces uses lags up to about 0.25 µs, with separate filters for the two positions within a gap. A second physical model conditions a diffuse plane-wave field on observed channels in the frequency domain, using a common time window per transmit, 49 directions and a 10% noise floor. It selects the angular half-width and speed using the inner receivers. Window placement differs between the two physical models.

**Why the inversion fails.** On UNC the plane-wave model chooses ±30° and 1600–1660 m/s. Assuming ±15° instead gives 1380 m/s in all eight files. With the delay model, the stored reference paths themselves give test NMSE 1.216. The sum of standardized negative inner errors, weighted by 0.5, updates the prior bank from the native RF benchmark. Layer RMSE is 90.39 m/s for 1540, 166.97 for fitted scalar delay and 117.21 for delay plus flow. Centered error barely changes (41.76 to 41.75). These exploratory prediction scores are unsuitable as a calibrated likelihood for local speed. The earlier coherence estimate remains a stronger scalar baseline.

[Prediction](channel_math.py) · [Acquisition split](channel_sweep.py) · [Scores and speed curves](results/continuous/masked.json)

Prepare the same RF cache as below with `python native_data.py`, then run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python channel_sweep.py
python channel_report.py
```

## Can native RF recover local speed differences?

**On eight UNC-liver simulations, a single fitted speed reduces layer RMSE from 90.39 to 50.87 m/s.** A spatial flow prior reaches 51.72 m/s. Removing each map's mean leaves nearly the same error. These measurements support average-speed correction. They provide little evidence for reliable recovery of local variations.

![UNC 1001 layer estimates, errors across eight simulations and global speed estimates in phantoms and calves](results/continuous/native.png)

| Fixed-depth RF focusing | Path RMSE | Layer RMSE | Layer RMSE after centering |
|---|---:|---:|---:|
| Fixed 1540 m/s | 103.55 | 90.39 | 41.76 |
| Fitted scalar | 52.99 | 50.87 | 41.76 |
| Flow, weight 0.5 | 55.12 | 51.72 | 41.47 |
| Flow, weight 1 | 57.68 | 53.87 | 41.42 |

**Native geometry.** We read the original Fullwave transmit–receive RF matrices. We use distinct transmit origins and receive coordinates, acquisition timing and a curved sector of radius 49.57 mm. For each of 24 tiles, we focus a local subaperture, using alternate local transmit elements and both interleaved receiver halves. Each trial speed from 1380 to 1660 m/s in 5 m/s steps gives a normalized receive coherence. We average the two receive scores. Both halves share transmit data.

**Reference.** For six angular columns and depths 12, 20, 28 and 36 mm, we compute radial harmonic means from the stored map and difference cumulative travel times to recover effective layer speeds. The first map row extends from 5 mm back to the surface by assumption. Omitting the first layer gives 42.43 m/s for the fitted scalar and 42.54 for the flow at weight 0.5. Files may share anatomy.

**Inference.** The same synthetic shape flow as below provides 32,768 contrasts. We add a uniform background speed, reject paths outside the grid and weight candidates by the exponential of the sum of standardized tile scores times the stated weight. The scalar uses the same offsets at weight 0.5. This coherence objective is a surrogate without a calibrated RF likelihood. In an exploratory variant that moves focus with trial speed to follow nominal echo time, layer errors are 45.03 for the scalar and 45.81 m/s for the flow. The physical locations can shift in this variant.

### Cross-check on measured RF

We also maximize mean focus coherence for a single global speed on frame zero of three Stanford phantom files and three Waterloo calf recordings. These tests do not supply local reference maps.

| Acquisition | Raw | Bandpass | Time variant | Comparator (m/s) |
|---|---:|---:|---:|---:|
| Stanford ATS 549 | 1425 | — | 1420 | 1460, published value for this model |
| Stanford phantom 4 | 1500 | — | 1515 | Unverified |
| Stanford phantom 5 | 1525 | — | 1530 | Unverified |
| Waterloo W10 | 1415 | 1500 | 1420 | 1568.38 |
| Waterloo W13 | 1380 | 1545 | 1405 | 1582.52 |
| Waterloo W15 | 1380 | 1520 | 1660 | 1577.44 |

Stanford uses the synthetic aperture track without an added tissue layer. Waterloo uses five near-normal plane waves and the stored through-transmission values for comparison. Strong low-frequency content prompted a 2–10 MHz bandpass control on the calf RF. The time variant includes this filter on Waterloo. Several estimates hit the search limits. Even the filtered fixed-depth estimates have a mean absolute error of 54.45 m/s, versus 36.11 for a constant 1540. Pulse echo and through transmission sample different paths.

Data from [Open-H-RF](https://arxiv.org/abs/2610.13616), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UNC-liver](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/unc-liver) by Zhuang et al. uses National Library of Medicine Visible Human anatomy. [Stanford-murine](https://doi.org/10.25452/figshare.plus.28291988) by Ali et al. and [the layered-media study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9127706/) supply the phantom context. [Waterloo-muscle](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/waterloo-muscle) by Xiao et al., LITMUS, supplies calf RF and scalar measurements. We provide derived scores and maps. All raw data remain in a local cache.

[Acquisitions](native_data.py) · [Focusing](native_focus.py) · [Numerical results](results/continuous/native.json)

Install the CPU dependencies and h5py with hdf5plugin. Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python native_data.py
python native_focus.py
python native_report.py
```

## What changes when the map grows from six to 24 cells?

**The finer grid helps on familiar shapes. On abdominal wall patterns, a depth profile explains most of the observed gain.** This experiment uses reference speed maps from 24 Open-H-RF UNC-liver simulations. We synthesize new pulse echoes from their pooled contrasts. The original Fullwave RF data and absolute background speed are outside this test.

![First UNC-derived pattern, its three estimates, pooled RMSE and replica disagreement](results/continuous/fine.png)

| Map RMSE in m/s ↓ | Uniform | Direct IS, 24 | SMC, 6 | SMC, 24 |
|---|---:|---:|---:|---:|
| 12 synthetic shapes | 21.42 | 16.08 | 23.12 | 17.84 |
| 12 UNC patterns | 44.15 | 44.12 | 48.34 | 46.72 |

We fit a 23-dimensional flow by flow matching on 32,768 synthetic inclusions and boundaries. The coarse control projects draws onto six block averages. Both use the same 24 complex echoes, a random delay slope and a complex Gaussian reflectivity integrated out of the likelihood. Direct importance sampling (IS) and sequential Monte Carlo (SMC) each spend 3,200 likelihood evaluations per run. SMC uses 128 particles, twelve quadratic temperature steps, systematic resampling and two Gaussian-reversible moves per step in latent space. Scores use the average of two separately seeded estimates. The 24-cell SMC minus six-cell SMC paired map bootstrap interval is [−8.55, −1.13] m/s on shapes and [−8.50, +4.05] on UNC.

**Sampling remains fragile.** On shapes, replica disagreement falls from 16.84 m/s with IS to 11.62 with fine SMC. On UNC it rises from 21.68 to 28.84. Median IS effective sample size is only 1.36 on UNC, while fine SMC retains a median of 4.5 distinct initial ancestors. Resampling alone does not resolve this instability.

### Do echoes add information beyond depth?

![Mean depth contrast and matched versus shifted echoes in twelve further files](results/continuous/depth.png)

After inspecting the first twelve UNC maps, we use their mean by depth and their residual RMS to recenter and rescale the flow. We test on twelve different files. The uniform estimate gives 38.03 m/s and the profile alone gives **28.03 m/s**. Applying a one-file cyclic shift to the posterior estimates breaks the echo–map pairing while keeping the same predictions.

| Additional UNC patterns | Correct echoes | Shifted echoes |
|---|---:|---:|
| Original flow, SMC | 37.92 | 36.26 |
| Profile + flow, IS | 26.53 | 27.96 |
| Profile + flow, SMC | 29.02 | 30.58 |

For profile + IS, the 95% paired bootstrap interval for the RMSE change relative to the profile alone spans −4.11 to +0.77 m/s. One cyclic shift is a diagnostic. Neither it nor the twelve-file comparison establishes reliable localization of individual heterogeneities. Files may share anatomical structure.

**Data.** [Zhuang et al. (2026)](https://doi.org/10.1109/TUSON.2025.3638314), [UNC / NC State / Stanford Fullwave abdominal wall](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/unc-liver), derived from the National Library of Medicine Visible Human Project, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Following the [Open-H-RF inventory](https://arxiv.org/abs/2610.13616), we use the first 320 depth samples and central 120 beams of each sector map, average 80 × 20 blocks, remove the mean and transfer the 4 × 6 pattern onto a Cartesian straight-ray phantom around 1540 m/s. This changes the geometry. Only derived figures, diagnostics and code are included.

[File IDs and range reader](unc_maps.py) · [Sampling results](results/continuous/fine.json) · [Depth control](results/continuous/depth.json)

Use the previous experiment's Python environment with h5py and hdf5plugin. Keep the local cache and intermediate arrays out of version control.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python unc_maps.py
python fine_smc.py
python fine_report.py
python depth_control.py
```

## How does a learned prior interact with the echo likelihood?

**A learned flow recovered tilted interfaces better than a Gaussian with the same training moments.** The explicit shape mixture still had the lowest observed error for those interfaces. Halving the log-likelihood weight helped the flow on unfamiliar curved boundaries but hurt it on tilted ones in the first fit.

![Map RMSE against likelihood exponent on three simulated families](results/continuous/map_flow.png)

| Map RMSE (m/s) | Gaussian | Explicit mixture | Flow | Flow, half weight |
|---|---:|---:|---:|---:|
| Inclusions | 12.09 | 11.94 | 12.58 | 12.24 |
| Tilted interfaces | 16.54 | 10.82 | 12.25 | 13.34 |
| Curved interfaces | 16.39 | 16.52 | 17.34 | 16.49 |

**Learning.** We train a velocity field by flow matching on 32,768 independent simulated maps, half smooth inclusions and half planar boundaries. A Helmert basis represents the six mean-centered contrasts with five coordinates. A three-hidden-layer network transports Gaussian draws with 32 midpoint steps. The curved family is excluded from training.

**Inversion.** We reuse 96 scenes per family from the shape experiment. Each prior has two banks of 32,768 maps each with matched delay classes. For the 24 complex measurements, we integrate out Gaussian reflectivity and weight candidates by likelihood raised to a power. Zero ignores the echoes, one uses the specified likelihood and intermediate powers change the target distribution. We compare the average of two estimated posterior means against truth.

**Uncertainty.** With full weight, all three paired 95% scene bootstrap intervals for flow minus explicit mixture include zero. Median effective sample sizes for the flow are only 3.2, 5.9 and 6.6. Changing the training seed while keeping latent draws and scenes fixed gives tilted-interface RMSE between 11.74 and 14.54 m/s across three fits. All three fits improve on curved boundaries at half weight. This sensitivity study cannot identify a universal likelihood weight. The benchmark uses simulated straight-ray propagation.

[Training and inversion](map_flow.py) · [Primary results](results/continuous/map_flow.json) · [Seed 422](results/continuous/prior422.json) · [Seed 423](results/continuous/prior423.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_map_flow
python map_flow.py
for seed in 422 423; do
  python prior_seeds.py "$seed" > "results/continuous/prior$seed.json"
done
```

## How much does the assumed shape matter?

**Giving the model a choice between smooth inclusions and planar boundaries reduced error by 31% on tilted interfaces.** The same change made inclusions harder to recover and gave no clear gain on curved boundaries. The result depends on which shapes the prior can express.

![Map error, repeatability and posterior weight on planar boundaries](results/continuous/mixture.png)

| Simulated family | Smooth only | Planar only | Equal mixture | Paired 95% interval for mixture minus smooth |
|---|---:|---:|---:|---:|
| Two inclusions | 10.10 | 19.45 | 11.94 | +0.81 to +2.83 |
| Tilted interfaces | 15.64 | 8.39 | 10.82 | −7.67 to −2.16 |
| Curved interfaces | 16.21 | 18.62 | 16.52 | −0.69 to +1.32 |

Map RMSE and differences are in m/s. The first two rows reuse all 192 cases from the reconstruction-loss experiment. A further 96 parabolic boundaries test a family absent from both priors. The planar component samples orientation, offset, transition width and signed amplitude. For every scene we integrate over Gaussian reflectivity and sample the six-cell contrast and delay class. Each column uses two independent banks of 32,768 candidates each. We average their posterior means and bootstrap scenes in pairs with the banks held fixed.

The mixture starts with equal numbers from the two families. Mean posterior mass on planar boundaries is 0.24, 0.79 and 0.43 across rows. The median effective sample sizes are only 3.0, 7.1 and 6.8 per bank. These probabilities are sensitive to Monte Carlo error.

**Budget control.** Keeping the full smooth bank and adding 32,768 planar candidates raises the computational budget twofold. Error on inclusions still rises from 10.10 to 11.24 m/s, while error on tilted interfaces falls to 8.50 m/s. Reducing the count of smooth draws explains only part of the tradeoff. These are simulated pulse-echo data with straight propagation paths.

[Prior and comparison](mixture_prior.py) · [Scores including both budget controls](results/continuous/mixture.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_mixture_prior
python mixture_prior.py
```

## Does sequential tempering recover more plausible maps?

**More reproducible peak locations did not translate into more accurate maps.** On 32 simulated scenes, the prior bank still had the lowest observed reconstruction error. The wider particle run agreed more often on the region with the largest absolute contrast, yet missed tilted interfaces more severely.

![Reconstruction error, disagreement between independent estimates and delay probabilities](results/continuous/allocation.png)

| Method | Map RMSE (m/s) | Replica RMS (m/s) | Peak TV | Delay TV | Peak Brier |
|---|---:|---:|---:|---:|---:|
| Prior bank | 11.58 | 10.42 | 0.319 | 0.471 | 0.728 |
| 512 particles | 13.56 | 14.15 | 0.300 | 0.225 | 0.764 |
| 4,096 particles | 14.59 | 10.27 | 0.187 | 0.280 | 0.801 |

We average two independently estimated posterior means for map RMSE. Replica RMS measures how far those two estimates differ. Total variation (TV) compares their probability vectors for the peak cell or the delay class. The peak Brier score uses the true peak location. All columns favor lower values. Agreement on these summaries cannot establish that all modes have been explored.

We repeat the first 16 inclusions and 16 tilted interfaces from the earlier seed-81 experiment. The six-cell prior always assumes two smooth inclusions. We integrate out Gaussian reflectivity and infer the map and delay class from 24 simulated complex measurements. Each method uses 32,768 likelihood evaluations per scene per replica. Prior banks are reused across scenes, so wall times differ.

- The 512-particle run uses 21 quadratic temperature steps with systematic resampling and three prior-preserving proposals per step. A median of 25 original ancestors survive. The paired scene bootstrap 95% interval for its change in RMSE versus the bank spans −1.07 to +5.37 m/s.
- The exploratory 4,096-particle run uses seven steps and one proposal per step. A median of 52 ancestors survive. On interfaces the two estimates differ by just 6.27 m/s RMS while reconstruction error reaches 18.20 m/s.

[Sampler and diagnostics](tempered_maps.py) · [Paired results](results/continuous/tempered.json) · [Allocation control](results/continuous/wide.json) · [Peak-location figure](results/continuous/tempered.png)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_tempered_maps
python tempered_maps.py
python wide_tempering.py
```

## Does training on reconstruction error reveal more useful modes?

**Two modes trained through simulated echoes reduced error on unfamiliar interfaces by 0.28 m/s relative to map PCA. Four modes removed that advantage.** Independent posterior runs differed by several m/s. The simpler map PCA remains a competitive baseline.

![Map RMSE after projecting the same estimated maps onto PCA and inverse-loss modes](results/continuous/risk.png)

| Output representation | New inclusions | Unseen tilted interfaces |
|---|---:|---:|
| Uncorrected posterior mean | 10.10 | 15.64 |
| Unrestricted linear decoder | 10.20 | 15.75 |
| PCA, two modes | 12.57 | 18.97 |
| Inverse loss, two modes | 12.52 | 18.69 |
| PCA, four modes | 10.24 | 15.79 |
| Inverse loss, four modes | 10.23 | 15.83 |

**Learning.** We generated 1,536 new six-cell training scenes with smooth inclusions. The pulse-echo operator simulates 24 complex measurements with uncertain delay and reflectivity. A Bayesian inversion integrates 14 complex reflector amplitudes and averages estimates from two independent banks of 32,768 candidates. Given posterior estimates X and true contrasts V, we fit a linear decoder W by least squares. The leading right singular vectors of XW minimize squared reconstruction error at a fixed output rank. The control projects the same decoded estimates onto principal components of V. Both use the same training maps.

**Evaluation.** We reused the previous 96 inclusion and 96 interface cases and their candidate banks. All values are RMSE in m/s. At rank two the paired 95% bootstrap intervals for the change from PCA were [−0.29, +0.19] on inclusions and [−0.39, −0.19] on interfaces. The intervals condition on the candidate banks. The inversion still runs in full before output compression.

**Restricting the prior instead.** A separate control projects each prior map onto the fitted modes before propagating echoes. With four modes, map PCA gave 9.81 and 16.83 m/s, versus 10.01 and 17.26 for the inverse-loss basis. Both paired intervals crossed zero. An output basis optimized for a given estimator need not be a good prior. The results are synthetic and use straight rays.

[Decoder, basis and scores](results/continuous/risk.json) · [Restricted prior](results/continuous/restricted.json) · [Code](inverse_basis.py)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_inverse_basis
python inverse_basis.py
python basis_control.py
```

## Can a learned basis recover unfamiliar shapes?

**Four principal components came close to the uncompressed model on new inclusions.** A two-dimensional autoencoder compressed the maps more accurately than two principal components, yet produced larger errors when reconstructing those inclusions from echoes.

![Compression and reconstruction errors on two families of unseen maps](results/continuous/compression.png)

| Representation | New inclusions | Unseen tilted interfaces |
|---|---:|---:|
| Flat map | 17.23 | 18.97 |
| Two prescribed patterns | 23.05 | 18.97 |
| Two principal components | 15.08 | 22.02 |
| Two-dimensional autoencoder | 17.81 | 20.25 |
| Four principal components | 10.19 | 16.63 |
| Uncompressed prior | 10.10 | 15.64 |

Values are map RMSE in m/s on 96 simulations per column. We trained on 8,192 mean-centered six-cell maps with two smooth inclusions. The test maps were generated independently and never projected onto the fitted basis before simulating the echoes. Tilted interfaces were absent from training and the prior.

The blue bars use the true map as input and measure compression alone. The green bars use 24 complex pulse-echo measurements. We marginalize 14 unknown complex reflector amplitudes analytically and sample the delay slope from −20, 0 and +20 ns. All models use the same two independent banks of 32,768 prior draws. We average their posterior means.

**Numerical limitation.** On inclusions, the four-component model improved on the flat map by 7.04 m/s (paired 95% bootstrap interval for the change [−9.59, −4.61]). Its independent estimates differed by 7.79 m/s RMS. The median of the smaller effective sample count per case was just 2.73. This comparison cannot resolve a 0.09 m/s difference between four components and the full prior. These are synthetic data and a coarse six-cell model.

[Scores and stability checks](results/continuous/compression.json) · [Code](learned_contrast.py)

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy scipy matplotlib
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_learned_contrast
python learned_contrast.py
```

## How much shape information do we need?

**A second spatial pattern reduced map error from 29.41 to 5.23 m/s in a controlled simulation.** We generated 48 new maps from a lateral pattern and a layer contrast. The one-pattern model cannot represent the layers. The two-pattern model knows both shapes and estimates their continuous amplitudes. An arbitrary six-cell map remains a harder problem.

![Two-mode map error and estimated amplitudes with posterior standard deviations](results/continuous/modes.png)

| Model fitted to the same 48 acquisitions | Map RMSE (m/s) |
|---|---:|
| Flat speed of 1540 m/s | 30.79 |
| Lateral pattern only, inferred delay | 29.41 |
| Both patterns, zero delay assumed | 5.25 |
| Both patterns, true delay supplied | 6.45 |
| Both patterns, delay marginalized | 5.23 |

The timing difference between marginalizing the delay and assuming zero is inconclusive. The paired 95% bootstrap interval for the RMSE change is [−0.55, +0.26] m/s. Even the oracle timing estimate has larger empirical error here. A few large mistakes can dominate RMSE in this small sample. The delay classification accuracy was 60.4%.

Each scene contains 14 unknown complex reflectors and 24 complex measurements. We integrate reflectivity analytically under a Gaussian prior. Both contrast amplitudes have independent zero-mean Gaussian priors with a standard deviation of 22 m/s. For this reference calculation, the linear timing error takes three equally likely slope coefficients (−20, 0, +20 ns). Refining the amplitude grid from 161 to 321 points per axis changed the posterior mean map by 0.14 m/s RMS. A numerical reference for two prescribed shapes does not validate reconstruction of arbitrary local heterogeneity.

[Full results](results/continuous/modes.json) · [Forward model](continuous_echo.py) · [Quadrature](two_modes.py)

```bash
python -m pip install numpy scipy matplotlib
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_two_modes
python two_modes.py
```

## Does a continuous posterior resolve timing uncertainty?

A simulated delay can mimic a speed change. We integrate over the complex reflectivity of 14 scatterers and allow continuous speed contrasts. Two experiments separate uncertainty in a single amplitude from uncertainty in an entire map.

**Known contrast pattern.** We generated 128 independent scenes with a random contrast amplitude and an unknown linear delay across the array. Integrating over the delay slope reduced amplitude RMSE from **1.79 to 1.24 m/s**. The paired 95% bootstrap interval for the change was [−0.75, −0.35] m/s. This easier problem supplies a numerical reference.

![Estimation residuals for a known pattern, with and without a delay variable](results/continuous/control.png)

**Six free speed cells.** We then sampled 20 new maps and repeated each acquisition with and without timing errors. Flat contrast gives 18.38 m/s. Errors below use the mean of two independently seeded particle runs for each continuous model.

| Truth | Three-level grid | Continuous, fixed timing | Continuous, unknown timing | Replica RMS, unknown timing |
|---|---:|---:|---:|---:|
| Aligned | 26.29 | 17.61 | 17.56 | 15.07 |
| Delay errors | 25.76 | 15.61 | 17.66 | 13.39 |

![Speed, reflector amplitudes and unseen echo errors](results/continuous/continuous.png)

The first three columns report centred speed RMSE in m/s. Replica RMS measures disagreement between the two posterior mean maps. The replicas still differ substantially at 1,024 particles each. With delay errors the paired 95% bootstrap interval for the change in contrast RMSE spans −0.27 to +4.42 m/s. Nominal 90% intervals under the unknown timing model cover only 72.5% of the 120 cell values. Relative reflectivity error is 1.04 and relative error on unseen echoes is 0.89. This experiment does not establish a general benefit for local mapping.

<details>
<summary>Generative model and numerical checks</summary>

The same 24 complex measurements and 12 unseen echoes as below use independent Gaussian speed priors centred at 1540 m/s with SD 22 m/s. We add an offset and a slope to the two-way travel time at the aperture midpoint, each with independent 20 ns SD after normalizing the half-aperture to one. The quadrature control varies only the slope and the amplitude of a known six-cell pattern. It integrates over ±4 standard deviations with a grid refinement check.

For free maps, sequential Monte Carlo tempers the marginal likelihood, resamples at a target effective fraction of 0.65 and uses three prior-preserving Metropolis proposals per stage. We average conditional complex reflectivity means and unseen echo predictions over the resulting particles. The 384-particle pilot uses the same scenes. The simulator retains straight paths and known reflector positions. All results in this section are synthetic.

```bash
python -m pip install numpy scipy matplotlib
export OPENBLAS_NUM_THREADS=1
python -m unittest test_continuous_echo
python contrast_control.py
python continuous_echo.py --pilot
python continuous_echo.py
```

[Quadrature](contrast_control.py) · [Particle inference](continuous_echo.py) · [Known shape](results/continuous/control.json) · [384 particles](results/continuous/pilot.json) · [1,024 particles](results/continuous/metrics.json)

</details>

## Can we estimate reflectivity and sound speed together?

In a synthetic straight-ray experiment, 24 complex echoes constrain six speed cells and 14 unknown complex reflector amplitudes. **Frequency diversity matters.** Across the wide aperture, replacing three repeats at 5 MHz with 4, 5 and 6 MHz reduced centred speed RMSE from 20.84 to 2.91 m/s when the model matched the simulator. The same three tones on a narrow aperture gave 5.86 m/s.

![Joint retrieval of sound speed and reflectivity and prediction of unseen echoes](results/joint_echo/joint.png)

The matched result is fragile. Moving each reflector by 60 µm in depth with random sign raised the wide-aperture error to 11.21 m/s. Perturbing cell speeds independently by up to 10 m/s caused an even larger failure.

| Centred RMSE (m/s) | Discrete model | Phase uncertainty | Model average | Flat contrast |
|---|---:|---:|---:|---:|
| Matched | 2.91 | 14.73 | 3.73 | 22.21 |
| Depth shift | 11.21 | 16.81 | 12.53 | 22.21 |
| Off grid | 26.17 | 19.85 | 19.84 | 22.72 |
| Both shifts | 26.58 | 20.93 | 21.06 | 22.72 |

![Effect of phase uncertainty on speed and held-out IQ](results/joint_echo/phase.png)

With off-grid speeds and known positions, model averaging reduced relative error on unseen echoes from 1.23 to 0.96. Local contrast remains hard to recover. These exploratory controls reuse the same 64 maps and four speckle draws per map. An independent continuous-speed test with uncertain positions is the next check.

<details>
<summary>Forward model and reproduction</summary>

We enumerate all 729 maps with speeds of 1510, 1540 or 1570 m/s, integrate out Gaussian reflectivity and average conditional amplitude estimates and predictions over the resulting posterior. Eight monostatic sites span 5.5 or 22 mm. Six unseen bistatic pairs at 4.5 and 5.5 MHz test noiseless prediction. The phase control matches covariance moments under small independent Gaussian slowness perturbations. Model averaging starts with equal prior odds for the two likelihoods and updates them from the observed echoes. The simulator assumes straight paths and nominal reflector sites. The measured-data benchmarks below address separate questions.

```bash
python -m pip install numpy scipy matplotlib
python -m unittest test_joint_echo
OPENBLAS_NUM_THREADS=1 python joint_echo.py
```

[Joint inference](joint_echo.py) · [Metrics, map IDs and additional depth controls](results/joint_echo/metrics.json)

</details>

## Does a wider reflection matrix help?

A wider band restored more **contrast**, but misplaced some of it. On the same 12 test simulations with 30 fixed transmitters and 180 receivers, 17 offsets had higher local error than the diagonal in 11 cases. The pooled difference was +0.97 m/s (paired 95% bootstrap interval +0.47 to +1.44). These small-sample results concern this network and firing mask.

| Focused input | Centred RMSE (m/s) | Predicted RMS contrast (m/s) |
|---|---:|---:|
| Flat map | 10.64 | 0.00 |
| Diagonal | **10.55** | 3.33 |
| 5 offsets | 10.69 | 4.20 |
| 17 offsets | 11.53 | 5.87 |

![Reference and prediction, per-phantom errors, and a separate reflector control](results/band/band.png)

In a separate single-depth simulation, changing only reflectivity lowered median correlation with the original 17-offset matrix to 0.13. Increasing sound speed by 20 m/s at fixed reflectivity gave 0.77. This motivates testing invariance to speckle with paired training data. The wider band is still a subset of the focused matrix.

<details>
<summary>Paired protocol, reflector control and reproduction</summary>

This reuses 16 training and 12 test phantoms from the [180-shot study](aperture/README.md). These are previously inspected NV-Raw2Insights-US k-Wave simulations. We read only the same three groups of ten transmitters (zero-based 35–44, 85–94 and 135–144) with all 180 receivers in each arm. The 17 common-midpoint offsets run from −2.4 to +2.4 mm in steps of 0.3 mm. The 5-offset subset stops at ±0.6 mm. Each pixel supplies log amplitude, real and imaginary normalised coherence, and its magnitude. Zeroing channels keeps the same 68-input architecture and parameter count. All models average three seeds after 40 epochs. Compare centred RMSE pooled over maps and paired bootstrap intervals over 12 phantoms. The flat map has zero contrast. The first map in manifest test order is displayed.

The last panel is a separate narrowband calculation with 65 point reflectors at 28 mm depth, two independent complex Gaussian reflectivity patterns and two uniform sound speeds (1540 and 1560 m/s). We focus at 1540 m/s and vary one or both factors in 64 paired trials. Absolute normalized inner products ignore global gain and phase. This tests the sensitivity of the data representation. It does not isolate reflectivity in the NVIDIA dataset or establish joint inversion.

Use Python 3.12 and g++ with OpenMP. Start with a **new** cache directory for partial files. Keep the older full files separate. The loader uses the pinned [Open-H-RF manifest](aperture/manifest.json) and checks ranges, HDF5 chunks, geometry and frequencies. Full-file hashes do not apply to these partial reads. Attribution and terms for [NVIDIA, CC BY 4.0](aperture/README.md#reproduce) are unchanged.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-nvraw.txt
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m aperture.band ../band-cache
python -m unittest test_band
```

[Code](aperture/band.py) · [Per-map errors and paired comparisons](results/band/metrics.json)
</details>

## What do all 180 transmit events reveal?

On **12 previously unused NV-Raw2Insights-US simulations**, learned IQ filters achieved 10.48 m/s local error after removing map means. A spatially uniform prediction scored 10.64 m/s. The IQ model recovered less than half the reference RMS contrast. Removing off-diagonal entries improved our focused model, so this experiment does not establish a benefit from the extra phase information.

![First new test case, focused matrix and reconstructed local contrasts](results/aperture/fields.png)

A second experiment trained models across six transmit budgets. With all 180 emissions, nominal 90% flow intervals covered **75.4%** of pixels. At 12 emissions, choosing six additional firings from predicted uncertainty gave no clear local advantage over spread or random choices.

[Matrix study, controls and reproducible commands](aperture/README.md) · [Calibration](results/aperture/generative.json) · [Active selection](results/aperture/active.json)

The study below retains the earlier 80-training, 24-test protocol. The new study uses 16 for training, 12 for calibration and 12 for testing. Scores across the two studies use different cases.

## Can a single probe recover spatial variations in sound speed?

On **24 held-out k-Wave simulations**, a small CNN reduced map RMSE by 23% relative to estimating one speed per phantom. Most of the gain came from estimating the average speed. After subtracting each map's mean, the error fell by only 6%. These are [NVIDIA NV-Raw2Insights-US simulations](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/nv-raw2insights-us). The Delft measurements below answer a separate question about transmission.

| Method | Wide receive angles | Narrow receive angles | Wide, after removing map means |
|---|---:|---:|---:|
| Fixed 1,540 m/s | 73.36 | 73.36 | 11.22 |
| One fitted speed | 14.33 | 13.98 | 11.22 |
| Spatial autofocus | 14.81 | 15.05 | 11.60 |
| CNN | **11.03** | **11.35** | **10.59** |
| Conditional flow, mean of 64 draws | 13.19 | 14.02 | 10.92 |

All entries are RMSE in m/s over the 32 × 32 reference grid. We used 5 complete pilot acquisitions and 30 of 180 transmit events per remaining file, with 80 simulations for training and 20 for calibration. The CNN and conditional flow use phase and focusing features derived from IQ. Both networks were frozen before narrowing the receive angles.

![First test phantom 0052 and worst flow case 0048, with samples and the distribution of mean speed](results/nvraw/draws.png)

**Where does the uncertainty estimate fail?** The flow's nominal 90% intervals covered 92.1% of all test pixels, yet only 36.0% on case 0048. The lower row deliberately shows this failure. All metrics retain it. A simple ensemble of training residuals also achieved a slightly better probability score than the flow.

[Methods, figures and data credits](nvraw/README.md) · [Run one case with pretrained weights](nvraw/README.md#reproduce-the-first-held-out-case) · [All test metrics](results/nvraw/transfer.json)

## What happens on a real agar phantom?

With 12 source views, **spreading them around the phantom reduced prediction error from 15.12 to 11.19 ns** relative to 12 adjacent views. We held out the same 612 central delays from nine views throughout. Predicting zero after calibration gives 14.10 ns RMSE.

![Apparent speed change and posterior uncertainty from 36 views alongside held-out errors at different angles](results/delft/delft.png)

| Training views | Phantom RMSE (ns) | 90% coverage | Simulated RMSE (ns) | Simulated coverage |
|---|---:|---:|---:|---:|
| 36 | 9.71 | 93.3% | 10.41 | 90.1% |
| 12 spread | 11.19 | 92.2% | 11.86 | 90.2% |
| 12 adjacent | 15.12 | 86.8% | 13.71 | 90.2% |
| 6 spread | 13.56 | 93.8% | 16.66 | 90.0% |

These are predictions of corrected **transmission** delays. Every view, including test views, uses peripheral rays for timing calibration. Absolute map error and pulse-echo performance remain open. The original simulations below provide known maps and exact multimodal references.

[Reconstruction](delft.py) · [Per-source errors and sampler diagnostics](results/delft/metrics.json)

<details>
<summary>Data, modelling assumptions and reproduction</summary>

Data from the [TU Delft DBUS system](https://ipeusctdb1.ipe.kit.edu/~usct/challenge/?page_id=73), available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). Credit N. V. Ruiter, M. Zapf, T. Hopp and K. van Dongen, [USCT data challenge](https://doi.org/10.1117/12.2272593), Proc. SPIE 10139, 101391N (2017). Figures and metrics derive from the agar and water measurements.

With the CPU environment below run `python delft.py ../delft-cache`. Allow roughly 670 MB of HTTP downloads and a few GB of working space. The script caches byte ranges, builds a sparse ZIP and verifies the selected records by CRC. Use a fresh cache if the source archive changes.

Cross-correlation matches 100 opposing receivers per source to a single water scan by relative angle. We remove an affine trend using peripheral rays beyond 40 mm and fit central rays within 35 mm. Every fifth source is reserved for testing. A straight-ray model on a 3 mm grid assumes a Gaussian slowness field (SD 1.5 µs/m, length 4.5 mm) and 10 ns independent noise. Apparent speed is relative to 1,490 m/s.

The table uses exact Gaussian predictions, including observation noise, and 32 matched simulations. With 36 views, 256 guided DDIM samples using an analytic conditional velocity yield 9.70 ns RMSE and 92.8% coverage. This check isolates sampling error. Transfer of a learned velocity field would require separate testing.

</details>

## What a second view reveals

Imagine two horizontal layers of equal thickness. Sound travels faster through the top one. Swapping the layers leaves the total travel time unchanged for any straight path from top to bottom. A pulse traveling sideways through just one layer can tell them apart.

![The top row compares the true sound speed with three reconstructions. The two-view reconstruction separates the slow and fast regions most clearly. The bottom row shows uncertainty.](results/tomography_maps.png)

The top row shows the simulated object, two single-view reconstructions and a reconstruction combining top-to-bottom and left-to-right measurements. In the bottom row, darker colors mean less uncertainty.

## How much did the map improve?

Even 1,024 measurements from one view gave a larger error than 256 split across two views.

| Measurement setup | Paths | Average map error (m/s) |
|---|---:|---:|
| One view, middle half | 256 | 20.19 |
| One view, full width | 256 | 17.71 |
| Two perpendicular views | 256 | **13.80** |
| One view, full width | 1,024 | 14.99 |

For each of 256 simulated maps, we computed the root mean square error (RMSE) across pixels, then averaged those errors. Lower is better. The figure above shows a separate example with two distinct regions.

**Scope.** The simulation places transmitters and receivers on opposite sides of the object and assumes sound travels in straight lines. The [pulse-echo study](reflection/) below uses a separate model for a probe that sends and receives on the same side.

<details>
<summary>How the maps and uncertainty estimates are calculated</summary>

The model divides a 32 mm square into 32 × 32 pixels. Each travel time is a sum of the time spent in each pixel along the path. This makes the calculation linear in *slowness*, the time needed to travel a unit distance.

The model assumes nearby pixels tend to have similar slowness. It combines that assumption with noisy travel times to calculate a Gaussian probability distribution over maps. The reconstructed speeds are the reciprocals of the estimated mean slowness values. The bottom row shows the standard deviation of slowness.

The 256 test maps follow the same statistical assumptions as the model. With two views, the 95% intervals contained the true pixel speed 95.0% of the time on average. A separate test repeats the measurement 128 times with different noise on the fixed object shown above.

[Compare all seven layouts](results/tomography_geometry.png) · [Simulation settings](results/settings.json) · [Map data](results/maps.json)

</details>

## Can a neural network fill in missing information?

A [small neural network](docs/learned_maps.md) corrected a single-view transmission map while preserving its predicted travel times. On 256 new maps with elliptical inclusions, average error fell from **10.50 to 8.11 m/s**. On Gaussian fields it rose from **18.02 to 18.65 m/s**. The same measurements can support several maps, so a good fit to travel times alone cannot validate a learned correction.

[Compare the maps](results/learned_maps/examples.png) · [Train on CPU](docs/learned_maps.md#reproduce-on-cpu) · [Code](learned_maps.py)

## Can a conditional flow recover both solutions?

We constructed a transmission problem with two plausible layer arrangements. On **512 new maps**, a neural flow reduced mean Wasserstein distance to the exact contrast distribution from **0.666 to 0.125** compared with a Gaussian of the same mean and variance. Its central 95% intervals covered 94.7% of true contrasts.

![A bimodal posterior and two conditional maps from the same simulated observation](results/conditional_flow/flow.png)

<details>
<summary>What the flow learns and how to run it</summary>

The two prior components have opposite mean maps and a shared covariance. An invisible top–bottom pattern is paired with a weak lateral signal. Conditioning on 256 travel times leaves one non-Gaussian direction. We supply that direction and the analytic log odds to isolate the sampling problem. The network learns only the scalar flow. Independent Gaussian residuals complete the 32 × 32 maps.

Two 48-unit tanh layers regress the velocity of a straight interpolation from independent standard normal noise to the target contrast. We train on 90 batches of 8,192 fresh scalar pairs, then integrate with an explicit midpoint solver. The figure selects the test case closest to equal mode probabilities. Distances average absolute quantile errors at 128 midpoint probabilities in whitened contrast units. Eight steps scored 0.127 and sixteen scored 0.125. This experiment does not establish full-map calibration on experimental echoes.

```bash
python -m pip install -r requirements-ml.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_conditional_flow
python conditional_flow.py
```

[Source](conditional_flow.py) · [Metrics and loss](results/conditional_flow/metrics.json)
</details>

## What changes with several hidden contrasts?

We now condition on 16 noisy travel times and sample three or six coupled slowness contrasts. With six contrasts the Gaussian with exact moments scored best on a global distribution metric, yet put **24.9%** of marginal draws between modes. The true probability is **6.66%**. Flow matching gave **15.0%** and diffusion **12.3%**.

![First two coordinates of posterior samples for the highest-entropy test observation at each dimension](results/multimode/modes.png)

<details>
<summary>Exact reference, training and reproduction</summary>

On an 8 × 8 grid, the depth patterns integrate to zero along all 16 rays. Each hidden coefficient has unit variance and mean ±2.5 given its sign. A lateral pattern sharing that sign leaves a weak signal in the travel times (10 ns noise SD). Neighbouring signs have a pairwise coupling of 0.4. Enumerating all 8 or 64 sign configurations gives the exact posterior. This is a transmission simulation with a prescribed prior.

Each neural model has two 96-unit tanh layers trained on 262,144 simulated pairs. The point regressor achieved contrast RMSE 2.146 and 2.168 versus 2.148 and 2.156 for the exact conditional mean. The flow uses eight midpoint steps and diffusion uses sixteen deterministic velocity-prediction DDIM steps. Each uses 16 network evaluations per draw. The exploratory physics variant uses the sufficient statistic obtained by multiplying the observations by the transposed response matrix.

| Hidden contrasts | Oracle Gaussian | Flow | Diffusion | Flow + physics | Diffusion + physics |
|---|---:|---:|---:|---:|---:|
| 3 | 0.00658 | 0.00565 | 0.00636 | 0.00459 | 0.00454 |
| 6 | 0.00266 | 0.00854 | 0.00878 | 0.00779 | 0.00866 |

Entries are mean squared maximum mean discrepancy to the analytic mixture over 256 held-out observations with 128 draws each. Lower is better within each row. The Gaussian kernel has squared bandwidth 6.25 times dimension. The unbiased estimate can be slightly negative. The JSON reports marginal 90% coverage, interval width and paired bootstrap intervals over observations for score differences. These intervals condition on a single training run. The two-coordinate plots select the most ambiguous test case by exact sign entropy.

```bash
python -m pip install -r requirements-ml.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_multimode
python multimode.py
```

[Source](multimode.py) · [Metrics and intervals](results/multimode/metrics.json)
</details>

## How does sampling scale to 16 hidden contrasts?

With 16 contrasts there are **65,536 possible sign patterns**. A Gaussian with exact moments scored best on the joint kernel metric but placed 24.5% of its marginal samples between modes. The true probability is 6.66%. The hybrid reaches it by construction, so we also check whether it learns the right probabilities for the signs.

![Joint kernel discrepancy, sign errors and mass between modes across four dimensions](results/scaling/scaling.png)

<details>
<summary>Model structure, controls and reproducible CPU run</summary>

This follow-up uses 256 rays on one 32 × 32 transmission grid at all four dimensions. Depth patterns integrate to zero. The measured lateral signatures form a matrix R with column norm 0.8 in noise units. We simulate the sufficient statistic directly with mean RᵀR s and covariance RᵀR. The prior favors equal neighboring signs with coupling 0.4. Every method sees the same held-out observations.

```mermaid
flowchart LR
  A[Projected delays] --> B[Masked sign network]
  B --> C[Reveal one sign]
  C -->|Signs left| B
  C -->|Complete| D[Conditional translation]
  E[Gaussian noise] --> D
  D --> F[Contrast samples]
```

The hybrid learns the masked discrete flow using binary cross entropy and independent uniform reveal times. Its continuous transport is exact conditional on the signs. The continuous flow regresses straight-line velocities with eight midpoint steps. Conditional RealNVP uses four affine couplings and explicit log density. The three learned models use 64-unit hidden layers and 480 updates of 256 examples per initialization. Guided diffusion uses 16 deterministic updates with four damped mean-field iterations per step for the sign posterior. It uses the known likelihood and prior. Model sizes and inference costs differ.

| Method at 16 contrasts | Joint MMD² ↓ | Sign probability MAE ↓ | Gap mass | ms per 128 draws |
|---|---:|---:|---:|---:|
| Gaussian with exact moments | 0.00046 | 0.0358 | 24.45% | 0.02 |
| Conditional RealNVP | 0.01346 | 0.0719 | 25.03% | 1.28 |
| Continuous flow | 0.03180 | 0.1255 | 27.58% | 1.42 |
| Hybrid | 0.00387 | 0.0389 | 6.67% | 2.62 |
| Guided diffusion | 0.00415 | 0.0347 | 7.13% | 1.88 |

We use 128 test observations per dimension and five seeds (103–107), with training data fixed across initializations. The Gaussian and guided controls vary only sampling noise. The first metric is an unbiased two-sample estimate against exact mixture draws with squared kernel bandwidth 6.25 times dimension. Compare within each dimension. Sign MAE measures the error in each probability of a positive contrast against its analytically integrated value. The gap is |z| < 1. Its probability is identical under both signs, regardless of the learned weights. Shading uses a 95% bootstrap over observations after averaging seeds.

Timings are median batched sampling costs on one CPU thread. They exclude training, projection, enumeration and obtaining oracle moments. The full benchmark peaked at 579 MiB of process memory on Linux. See the JSON for individual seeds and RealNVP test negative log likelihood.

Use Python 3.12 on Linux. From the repository root, run

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest test_scaling
python scaling.py
```

[CPU demo](demo.ipynb) · [Source](scaling.py) · [All metrics](results/scaling/metrics.json)
</details>

## What can a single probe measure?

A single echo time tells us the ratio of depth to sound speed. Measuring the same reflector from several positions lets us use the curvature of the arrival times to estimate both. The [pulse-echo benchmark](reflection/) compares five layouts with 16 traces each and integrates out the unknown complex reflectivity.

Across 256 simulated trials, fixing a reflector 0.1 mm away from its actual lateral position gave a sound-speed RMSE of 20.51 m/s. Estimating that position jointly with speed and depth reduced the error to **9.98 m/s** on the same echoes, using a 30 mm monostatic aperture.

The nonlinear experiment uses synthetic IQ spectra for one point in a homogeneous medium. A separate linearized map experiment assumes distinguishable echoes. Neither experiment has been validated on realistic RF data.

[Run the pulse-echo experiments](reflection/README.md) · [View the IQ results](reflection/results/iq.csv)

## Try the transmission model

From the repository root, run the [two-cell example](reference.py) with Python alone.

```sh
python reference.py
```

The first path crosses both cells equally, so it leaves the uncertainty in their difference in travel time per metre unchanged. The second path crosses more of one cell than the other. Watch the uncertainty drop from 14.14 to 2.77 µs/m.

<details>
<summary>Run the tests and reproduce the figures</summary>

Tested with Python 3.12 on CPU. Run these commands in a fresh virtual environment from the repository root. They overwrite the generated files in `results/`.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python tomography.py
python figures.py
```

</details>

[Full results](results/metrics.csv) · [Reconstruction code](tomography.py)

## Code licence

The original project code is available under the [MIT License](LICENSE). Third-party software, datasets and derived data retain their respective licences and attribution requirements.
