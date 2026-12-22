"""Flow matching on the non-Gaussian coordinate of a 32 x 32 posterior."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, ndtr, ndtri

from tomography import N, NOISE, condition, coords, geometry, prior, speed

OUT = Path("results/conditional_flow")


def setup():
    """Equal mixture with means +/-template and a shared spatial covariance."""
    a = geometry(16, 16, 1., 1)
    k = prior()
    gain, cov = condition(a, k)
    innovation = a@k@a.T + NOISE**2*np.eye(len(a))
    x, z = coords()
    hidden = np.where(z.ravel() < N/2, 1., -1.)
    visible = np.cos(np.pi*x.ravel()/N)
    # Set a unit Mahalanobis distance from zero in observation space.
    av = a@visible
    visible /= np.sqrt(av@np.linalg.solve(innovation, av))
    hidden *= 3/np.sqrt(hidden@np.linalg.solve(k, hidden))
    template = visible+hidden
    logit_vector = 2*np.linalg.solve(innovation, a@template)
    r = template-gain@(a@template)
    precision_r = np.linalg.solve(cov, r)
    separation = np.sqrt(r@precision_r)
    return a, k, template, logit_vector, gain, cov, r/separation, precision_r/separation, separation


def simulate(model, count, seed):
    a, k, template, direction, gain, _, _, contrast, _ = model
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1., 1.], size=(count, 1))
    truth = sign*template+rng.standard_normal((count, len(k)))@np.linalg.cholesky(k).T
    y = truth@a.T+NOISE*rng.standard_normal((count, len(a)))
    base = y@gain.T
    return y@direction, (truth-base)@contrast, base, truth


def train(separation):
    from sklearn.neural_network import MLPRegressor

    rng = np.random.default_rng(611)
    net = MLPRegressor(hidden_layer_sizes=(48, 48), activation="tanh", random_state=612,
                       batch_size=512, learning_rate_init=.003)
    for _ in range(90):
        n = 8192
        sign = rng.choice([-1., 1.], n)
        logit = 2*(sign+rng.normal(size=n))
        source = rng.normal(size=n)
        target = sign*separation+rng.normal(size=n)
        time = rng.random(n)
        point = (1-time)*source+time*target
        net.partial_fit(np.column_stack([point/3, 2*time-1, logit/3]), target-source)
    return net


def integrate(net, logit, source, steps):
    """Explicit midpoint solver. Rows are observations, columns are base draws."""
    def velocity(z, t):
        features = np.column_stack([z.ravel()/3, np.full(z.size, 2*t-1),
                                    np.repeat(logit/3, z.shape[1])])
        return net.predict(features).reshape(z.shape)

    z = np.broadcast_to(source, (len(logit), len(source))).copy()
    dt = 1/steps
    for i in range(steps):
        mid = z+.5*dt*velocity(z, i*dt)
        z += dt*velocity(mid, (i+.5)*dt)
    return z


def exact_cdf(x, weight, separation):
    return weight*ndtr(x-separation)+(1-weight)*ndtr(x+separation)


def exact_quantiles(u, weight, separation):
    lo, hi = np.broadcast_arrays(np.full_like(u, -15.), np.full_like(weight, 15.))
    for _ in range(45):
        mid = (lo+hi)/2
        left = exact_cdf(mid, weight, separation) < u
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return (lo+hi)/2


def reconstruct(model, base, values, rng):
    """Complete the sampled coordinate with the independent Gaussian remainder."""
    _, _, _, _, _, cov, axis, contrast, _ = model
    noise = rng.normal(size=(len(values), len(axis)))@np.linalg.cholesky(cov).T
    return base+noise+(values-noise@contrast)[:, None]*axis


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = setup()
    d = model[-1]
    net = train(d)
    logits, truth, base, _ = simulate(model, 512, 613)
    w = expit(logits[:, None])
    u = (np.arange(128)+.5)/128
    normal = ndtri(u)
    exact = exact_quantiles(u, w, d)
    gaussian = (2*w-1)*d+np.sqrt(1+4*w*(1-w)*d**2)*normal
    results = dict(separation=d, test_maps=len(w), training_loss=net.loss_curve_)
    predictions = {"Moment Gaussian": gaussian, "Flow 8": integrate(net, logits, normal, 8),
                   "Flow 16": integrate(net, logits, normal, 16), "Exact": exact}
    for label, values in predictions.items():
        lower, upper = np.array([np.interp([.025, .975], u, row) for row in values]).T
        positive = (values > 0).mean(axis=1)
        results[label] = dict(mean_w1=np.abs(values-exact).mean(),
                              sign_mae=np.abs(positive-(1-exact_cdf(0, w[:, 0], d))).mean(),
                              coverage95=((lower <= truth) & (truth <= upper)).mean(),
                              width95=(upper-lower).mean(), min_gap=np.diff(values).min())
    idx = np.argmin(abs(logits))
    draws = integrate(net, logits[idx:idx+1], ndtri(np.array([.25, .75])), 16)[0]
    maps = reconstruct(model, base[idx], draws, np.random.default_rng(615))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for name, style in [("Exact", "k-"), ("Flow 16", "C0--"), ("Moment Gaussian", "C3:")]:
        axes[0].plot(predictions[name][idx], u, style, label=name, lw=2)
    axes[0].set(xlabel="Whitened contrast", ylabel="Cumulative probability",
                title=f"Ambiguous data (p = {w[idx,0]:.3f})")
    axes[0].legend(fontsize=8)
    for ax, image, q in zip(axes[1:], maps, [25, 75]):
        im = ax.imshow(speed(image.reshape(N, N)), vmin=1480, vmax=1600, cmap="RdBu_r")
        ax.set(xticks=[], yticks=[], title=f"Contrast quantile {q}%")
    fig.colorbar(im, ax=axes[1:], label="Speed (m/s)", shrink=.78)
    fig.savefig(OUT/"flow.png", dpi=150)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(results["Flow 16"])


if __name__ == "__main__":
    main()
