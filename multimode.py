"""Coupled, partially observed layer contrasts with an exact mixture posterior."""
from itertools import product
import json
from pathlib import Path
from time import process_time

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, softmax
from scipy.spatial.distance import cdist

from tomography import geometry

OUT = Path("results/multimode")
DRAWS = 128
SCALE = 2.5


def setup(d):
    # 8 x 8 mm field. Vertical cosine profiles have zero integral on every ray.
    a = geometry(4, 4, 1., 1, n=8)
    phase = np.pi*(np.arange(8)+.5)[:, None]*np.arange(1, d+1)/8
    hidden = np.repeat(np.cos(phase), 8, axis=0)
    visible = np.tile(np.cos(phase), (8, 1))
    # Keep the direction of each visible signature and equalize its energy.
    visible *= 8/np.linalg.norm(a@visible, axis=0)
    response = a@visible/10
    signs = np.array(list(product([-1., 1.], repeat=d)))
    logprior = .4*(signs[:, 1:]*signs[:, :-1]).sum(1)
    return signs, logprior, response, hidden, visible


def simulate(spec, n, rng):
    signs, logprior, response, _, _ = spec
    s = signs[rng.choice(len(signs), size=n, p=softmax(logprior))]
    y = s@response.T + rng.normal(size=(n, len(response)))
    z = SCALE*s + rng.normal(size=s.shape)
    return y, z


def posterior(spec, y):
    signs, logprior, response, _, _ = spec
    return softmax(logprior-.5*cdist(y, signs@response.T, "sqeuclidean"), axis=1)


def reference(spec, p, n, rng):
    signs = spec[0]
    idx = np.array([rng.choice(len(signs), size=n, p=w) for w in p])
    return SCALE*signs[idx]+rng.normal(size=(*idx.shape, signs.shape[1]))


def moments(spec, p):
    modes = SCALE*spec[0]
    mu = p@modes
    delta = modes[None]-mu[:, None]
    cov = np.eye(modes.shape[1])+np.einsum("bi,bij,bik->bjk", p, delta, delta)
    return mu, cov


def interpolate(z, eps, t, kind):
    if kind == "Flow":
        return (1-t)*eps+t*z, z-eps
    theta = t*np.pi/2
    return np.sin(theta)*z+np.cos(theta)*eps, np.cos(theta)*z-np.sin(theta)*eps


def fit(spec, kind, seed, project=False):
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    net = MLPRegressor(hidden_layer_sizes=(96, 96), activation="tanh",
                       learning_rate_init=.003, batch_size=512, random_state=seed+1)
    for _ in range(64):
        y, z = simulate(spec, 4096, rng)
        if project:
            y = y@spec[2]
        x, target = y, z
        if kind != "Point":
            eps = rng.normal(size=z.shape)
            t = rng.random((len(z), 1))
            xt, target = interpolate(z, eps, t, kind)
            x = np.hstack([y, xt/2, 2*t-1])
        net.partial_fit(x, target)
    return net


def sample(net, kind, y, noise, steps):
    """Midpoint flow and deterministic velocity-prediction DDIM, equal NFE."""
    if steps % 2:
        raise ValueError("Use an even number of network evaluations")
    cond = np.repeat(y, noise.shape[1], axis=0)
    x = noise.reshape(len(cond), -1).copy()

    def velocity(z, t):
        return net.predict(np.column_stack([cond, z/2, np.full(len(z), 2*t-1)]))

    if kind == "Flow":
        dt = 2/steps
        for i in range(steps//2):
            mid = x+.5*dt*velocity(x, i*dt)
            x += dt*velocity(mid, (i+.5)*dt)
    elif kind == "Diffusion":
        angle = np.pi/(2*steps)
        for i in range(steps):
            x = np.cos(angle)*x+np.sin(angle)*velocity(x, i/steps)
    else:
        raise ValueError(kind)
    return x.reshape(noise.shape)


def score(spec, p, draws, truth):
    # Unbiased estimate of squared kernel MMD to a Gaussian mixture via analytic
    # Gaussian integration. Finite-sample estimates can be slightly negative.
    centers = SCALE*spec[0]
    d = centers.shape[1]
    h = d*SCALE**2
    kernel = (h/(h+2))**(d/2)*np.exp(-cdist(centers, centers, "sqeuclidean")/(2*(h+2)))
    values = []
    for z, w in zip(draws, p):
        within = np.exp(-cdist(z, z, "sqeuclidean")/(2*h))
        cross = (h/(h+1))**(d/2)*np.exp(-cdist(z, centers, "sqeuclidean")/(2*(h+1)))
        values.append((within.sum()-len(z))/(len(z)*(len(z)-1))+w@kernel@w-2*cross.mean(0)@w)
    lo, hi = np.quantile(draws, [.05, .95], axis=1)
    return dict(mmd2=float(np.mean(values)), central_mass=np.mean(np.abs(draws) < 1),
                coverage90=np.mean((lo <= truth) & (truth <= hi)),
                width90=(hi-lo).mean(), rmse=np.mean((draws.mean(1)-truth)**2)**.5), np.array(values)


def run(d):
    spec = setup(d)
    rng = np.random.default_rng(4300+d)
    y, truth = simulate(spec, 256, rng)
    p = posterior(spec, y)
    mu, cov = moments(spec, p)
    noise = rng.normal(size=(len(y), DRAWS, d))
    samples = {"Exact": reference(spec, p, DRAWS, rng),
               "Gaussian": mu[:, None]+noise@np.linalg.cholesky(cov).transpose(0, 2, 1)}
    report = {"exact_central_mass": ndtr(1-SCALE)-ndtr(-1-SCALE),
              "oracle_mean_rmse": np.mean((mu-truth)**2)**.5}
    costs = {}
    for kind in ["Point", "Flow", "Diffusion"]:
        start = process_time()
        net = fit(spec, kind, 3100+d)
        costs[kind] = process_time()-start
        if kind == "Point":
            report["point_rmse"] = np.mean((net.predict(y)-truth)**2)**.5
        else:
            samples[kind] = sample(net, kind, y, noise, 16)
    # Exploratory ablation. The sufficient statistic discards pure noise directions.
    for kind in ["Flow", "Diffusion"]:
        start = process_time()
        net = fit(spec, kind, 3100+d, project=True)
        costs[kind+" projected"] = process_time()-start
        samples[kind+" projected"] = sample(net, kind, y@spec[2], noise, 16)
    report["training_cpu_s"] = costs
    errors = {}
    for label, z in samples.items():
        report[label], errors[label] = score(spec, p, z, truth)
    idx = rng.integers(len(y), size=(2000, len(y)))
    for other in ("Gaussian", "Diffusion"):
        delta = errors["Flow"]-errors[other]
        report["flow_minus_"+other] = np.quantile(delta[idx].mean(1), [.025, .975]).tolist()
    for kind in ["Flow", "Diffusion"]:
        delta = errors[kind+" projected"]-errors[kind]
        report[kind+"_projection_delta"] = np.quantile(delta[idx].mean(1), [.025, .975]).tolist()
    # Highest exact posterior entropy among the test cases.
    i = np.argmin(np.sum(p*np.log(p), axis=1))
    report["example_index"] = int(i)
    return report, {k: v[i] for k, v in samples.items()}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    results = {}
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.9), layout="constrained", sharex=True, sharey=True)
    for row, d in zip(axes, [3, 6]):
        report, example = run(d)
        results[str(d)] = report
        print(d, report, flush=True)
        for ax, (label, z) in zip(row, example.items()):
            ax.scatter(*z[:, :2].T, s=12, color="#146e78", alpha=.62, edgecolor="none")
            ax.axvline(0, color=".7", lw=.65)
            ax.axhline(0, color=".7", lw=.65)
            ax.set(xlim=(-7, 7), ylim=(-7, 7), xticks=[-5, 0, 5], yticks=[-5, 0, 5])
            if d == 3:
                ax.set_title(label.replace(" projected", " + physics"), fontsize=10)
            else:
                ax.set_xlabel("Contrast 1")
        row[0].set_ylabel(f"{d}D  /  Contrast 2")
    fig.savefig(OUT/"modes.png", dpi=150)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
