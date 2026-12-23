# Mapping the speed of sound with ultrasound

An ultrasound pulse travels faster through some materials than others. By measuring how long pulses take to cross an object along different paths, we can build a map of the local speed of sound.

[Transmission](#what-a-second-view-reveals) · [Single-probe pulse-echo](#what-can-a-single-probe-measure) · [Pulse-echo research note (PDF, French)](reflection/Reflection.pdf)

**Is it better to take more measurements from one side or add a second view?** In this simulation, two views at right angles reduced the average map error by **22.1%** at the same measurement count.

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

[Source](conditional_flow.py) · [Metrics and loss](results/conditional_flow/metrics.json) · [LaTeX section](docs/conditional_flow.tex)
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

[Source](multimode.py) · [Metrics and intervals](results/multimode/metrics.json) · [LaTeX section](docs/multimode.tex)
</details>

## What can a single probe measure?

A single echo time tells us the ratio of depth to sound speed. Measuring the same reflector from several positions lets us use the curvature of the arrival times to estimate both. The [pulse-echo benchmark](reflection/) compares five layouts with 16 traces each and integrates out the unknown complex reflectivity.

Across 256 simulated trials, fixing a reflector 0.1 mm away from its actual lateral position gave a sound-speed RMSE of 20.51 m/s. Estimating that position jointly with speed and depth reduced the error to **9.98 m/s** on the same echoes, using a 30 mm monostatic aperture.

The nonlinear experiment uses synthetic IQ spectra for one point in a homogeneous medium. A separate linearized map experiment assumes distinguishable echoes. Neither experiment has been validated on realistic RF data.

[Run the pulse-echo experiments](reflection/README.md) · [Read the note (PDF, French)](reflection/Reflection.pdf) · [View the IQ results](reflection/results/iq.csv)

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

[Full results](results/metrics.csv) · [Reconstruction code](tomography.py) · [Research note (LaTeX)](docs/main.tex)
