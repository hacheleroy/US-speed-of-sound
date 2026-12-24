# From channel IQ to a distribution of speed maps

This is a CPU study of simulated pulse-echo data. It evaluates a predicted field against the simulation parameters. The independent [Delft experiment](../README.md#what-happens-on-a-real-agar-phantom) assesses transmission delays on an agar phantom. The [analytic benchmarks](../README.md) remain the tests of identifiability and exact posterior agreement.

## Reproduce the first held-out case

Run from the repository root on Linux with Python 3.12. The small example downloads about 39 MB. Its only inputs to the networks are IQ-derived features and geometry. The label is used for scoring. The [weights](../results/nvraw/weights.npz) are plain arrays.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-nvraw.txt
python -m nvraw.example ../nvraw-cache
```

This saves the CNN prediction, the 64 generated speed fields and the reference for validation file 0052 in `example.npz` inside the cache. Expected map RMSE is 10.30 m/s for the CNN and 11.87 m/s for the sample mean. See the [notebook](../demo.ipynb) for an offline comparison using the stored results.

## Reproduce the experiment

Use a dedicated cache and a filesystem supporting sparse files. The full command also needs g++ with OpenMP. It fetches about 6.0 GB of selected ranges, checks the five complete files by SHA-256 and verifies byte ranges and the HDF5 chunk index for partial files. The latter are sparse working files with missing data outside the selected regions. Access them only through the supplied loader. Their combined apparent size is about 30 GB. Use a fresh cache after changing any feature extraction code.

```bash
bash nvraw/run.sh ../nvraw-cache
python -m unittest -q
```

The [manifest](manifest.json) records the source paths, splits and full-file hashes. Internal IDs 0–829 refer to train files. IDs 830–922 refer to validation files after subtracting 830. We used the first five training files as pilots. NumPy generator seed 20261224 selected 100 more training files without replacement (80 fit, 20 calibration), then 24 of the 93 official validation files as the held-out test. All 129 target arrays had distinct hashes. The study uses one training seed per network. Differences across simulated phantoms do not measure training-seed uncertainty.

## P0 and P1 · Five complete acquisition matrices

Each k-Wave simulation provides 180 single-element firings, 180 receivers, 1,024 complex samples per trace and a 32 × 32 speed field. [The loader](focus.py) checks element positions, grid coordinates, sampling at 13.33 MHz and demodulation at 6.5 MHz. It reads the initial delay per file. Relative reciprocity error, the Frobenius norm of the antisymmetric difference divided by the matrix norm, was 2.4–2.9%.

[Delay-and-sum](focus.cpp) uses an F-number of 1.25, linear IQ interpolation and phase compensation on both paths. We compare 1,540 m/s with a straight-ray integral of the supplied slowness field at 32 midpoints. Both B-modes use the same display scale. The mean coherence factor is the pixel average of the squared coherent sum divided by the product of channel count and summed channel energy. It rose from 0.00903 to 0.01284 across five cases and decreased on file 0000, shown below. This tests focus under approximate propagation. The supplied 32 × 32 map is much coarser than the B-mode.

![Two B-modes of training case 0000 and the change in coherence on each pilot](../results/nvraw/focus.png)

## P2 · Two deterministic estimates

A single-transmit receive-coherence sweep failed on the pilots (147.08 m/s RMSE). We therefore used [paired subapertures](inverse.py) for the main study. We read transmit indices 35–44, 85–94 and 135–144, with all receive channels available. Each of 1,152 focal locations uses the nearest transmit group. We shift five-element transmit and receive subapertures by five elements in opposite directions to keep their midpoint fixed.

* **Bulk** sweeps 1,300–1,740 m/s at 10 m/s intervals, smooths the loss and interpolates its minimum. The objective averages one minus the cosine of the phase difference, weighted by the magnitude of the complex cross product.
* **Spatial** starts there and applies 24 Adam updates to an 8 × 8 speed correction. Differentiable straight-ray beamforming uses 16 quadrature points and detached reliability weights, with penalties on the correction and its first differences. Bilinear interpolation gives the 32 × 32 output.

This is a compact adaptation of [differentiable beamforming for ultrasound autofocusing](https://arxiv.org/abs/2410.03008). It uses a different loss, aperture and iteration budget from the 400-iteration DBUA illustration in the dataset card. No score is attributed to the authors' implementation. On test data the mean phase objective fell from 0.0359 to 0.0303 while map RMSE increased from 14.33 to 14.81 m/s. A separate linear calibration of bulk speed against training map means reached 13.13 m/s.

## P3 and P4 · Learning from phase residuals

Both estimators use the same 17-channel input on the reference grid. It contains phase statistics around five candidate speeds relative to the bulk estimate, echo amplitude, sample support, geometry and autofocus outputs. No reference speed or cyst labels enter the features.

The [12,410-parameter CNN](point.py) regresses the residual from the bulk estimate with mean squared error for 32 epochs. Its paired RMSE reduction relative to Bulk was 3.30 m/s (95% bootstrap interval 0.30–7.08, 5,000 resamples of 24 maps). Most of the gain comes from the map average. The error on the mean speed fell from 8.91 to 3.11 m/s, while the error on mean-centred fields fell from 11.22 to 10.59 m/s.

The [7,969-parameter conditional flow](flow.py) fits a velocity field for 60 epochs in residual coordinates whitened using training-set cosine-transform band energies. At angle θ the training state combines Gaussian noise with weight cos θ and the whitened residual with weight sin θ. The target is its angular derivative. We use 16 rotation steps per draw and 64 draws per observation. This learns a conditional law given compressed IQ features. An exact posterior given the complete reflection matrix is unavailable.

![First held-out case under the two receive settings with a shared speed scale](../results/nvraw/maps.png)

## P5 · What changes with receive angle?

At the same focal points, we reduced the allowed lateral offset for the receive groups from approximately 0.4 to 0.2 times depth, keeping their size and pair count fixed. This changes the sampled receive angles while keeping the transmit grouping unchanged. Neither network was retrained.

The flow mean lost 0.82 m/s under this change (paired 95% interval 0.19–1.41). The CNN lost 0.32 m/s (−0.04 to 0.72). The flow's marginal continuous ranked probability score was 6.65 m/s versus 6.50 for a simple ensemble adding all 80 training residual fields to each test bulk estimate. Lower is better. These are empirical ensemble scores with different ensemble sizes.

For the wide setting the 5th–95th percentiles covered 92.1% of reference pixels with mean width 41.0 m/s. The calibrated alternative uses the sample mean plus or minus 1.634 sample standard deviations, estimated from pooled standardized errors on 20 separate calibration maps. Its coverage was 92.8%, with width 42.1 m/s. Pixels within a map are correlated. These are marginal summaries, with no simultaneous coverage guarantee.

![Paired errors, errors after removing field means and per-case interval coverage](../results/nvraw/transfer.png)

File 0048 had the largest wide-angle flow RMSE (38.01 m/s). Its raw intervals covered 36.0% of its pixels and rescaling raised this to 38.7%. All headline metrics retain this case. The [diagnostic](../results/nvraw/diagnostics.json) also reports sensitivity to excluding it. The top row below follows manifest order. The bottom row is selected by the largest error.

![Two generated fields, their ensemble mean and the distribution of mean speed on files 0052 and 0048](../results/nvraw/draws.png)

## Attribution

NVIDIA Corporation, [NV-Raw2Insights-US](https://huggingface.co/datasets/nvidia/NV-Raw2Insights-US), 2026. We used the [Open-H-RF conversion](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/385b5b783dbbbff87dcc12c7af7a025ae39b5cd1/nv-raw2insights-us), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures show selected reference maps and our reconstructions, generated samples and aggregate statistics. Processing includes cropping, subsampling, interpolation, beamforming and model fitting. No raw channels are redistributed.
