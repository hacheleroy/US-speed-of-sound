"""Learn a shared local residual on top of a straight-ray reconstruction."""
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import orth

from tomography import N, NOISE, SIGMA, condition, coords, geometry, prior, speed

OUT = Path("results/learned_maps")
WINDOW = 5


def inclusions(rng, count):
    """Two signed, randomly oriented elliptical inclusions per image."""
    x, z = coords()
    maps = np.zeros((count, N, N))
    for image in maps:
        for sign in (-1, 1):
            cx, cz = rng.uniform(6, N-6, 2)
            a, b = rng.uniform(3, 7, 2)
            theta = rng.uniform(0, np.pi)
            c, s = np.cos(theta), np.sin(theta)
            u = (x-cx)*c + (z-cz)*s
            v = (z-cz)*c - (x-cx)*s
            image[(u/a)**2 + (v/b)**2 < 1] += sign*rng.uniform(12, 24)
    return maps.reshape(count, -1)


def patches(maps):
    images = maps.reshape(-1, N, N) / SIGMA
    pad = WINDOW // 2
    padded = np.pad(images, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    return sliding_window_view(padded, (WINDOW, WINDOW), axis=(1, 2)).reshape(-1, WINDOW**2)


def fit(base, truth, seed):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor

    x = patches(base)
    target = (truth-base).ravel()/SIGMA
    linear = Ridge(alpha=1.).fit(x, target)
    neural = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", batch_size=1024,
                          random_state=seed)
    for _ in range(40):
        neural.partial_fit(x, target)
    return linear, neural


def null_component(residual, basis):
    """Remove row-space components using an orthonormal basis for range(A.T)."""
    return residual - (residual @ basis) @ basis.T


def corrections(base, linear, neural, basis):
    features = patches(base)
    lin = SIGMA*linear.predict(features).reshape(base.shape)
    net = SIGMA*neural.predict(features).reshape(base.shape)
    return {"Gaussian": base, "Linear": base+lin,
            "Linear (null)": base+null_component(lin, basis), "Neural": base+net,
            "Neural (null)": base+null_component(net, basis)}


def evaluate(truth, data, estimates, A):
    result = {}
    rng = np.random.default_rng(99)
    idx = rng.integers(len(truth), size=(2000, len(truth)))
    base = estimates["Gaussian"]
    for name, estimate in estimates.items():
        errors = np.sqrt(np.mean((speed(estimate)-speed(truth))**2, axis=1))
        if name == "Gaussian":
            ref = errors
        change = errors-ref
        result[name] = dict(mean_rmse_m_s=errors.mean(), delta_m_s=change.mean(),
                            delta_ci95=np.quantile(change[idx].mean(axis=1), [.025, .975]).tolist(),
                            delay_rmse_ns=np.mean((estimate@A.T-data)**2)**.5,
                            max_delay_change_ns=np.abs((estimate-base)@A.T).max())
    return result


def figure(examples):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), layout="constrained")
    for row, (label, images) in zip(axes, examples.items()):
        for ax, (name, image) in zip(row, images.items()):
            plot = ax.imshow(speed(image.reshape(N, N)), vmin=1485, vmax=1595, cmap="RdBu_r")
            ax.set(xticks=[], yticks=[])
            if row[0] is axes[0, 0]:
                ax.set_title(name)
        row[0].set_ylabel(label)
    fig.colorbar(plot, ax=axes, label="Speed (m/s)", shrink=.8)
    fig.savefig(OUT/"examples.png", dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = geometry(16, 16, 1., 1)
    K = prior()
    gain, _ = condition(A, K)
    basis = orth(A.T)
    rng = np.random.default_rng(7100)
    train = inclusions(rng, 384)
    data = train@A.T + rng.normal(0, NOISE, (len(train), len(A)))
    linear, neural = fit(data@gain.T, train, 71)
    results = dict(training_maps=len(train), epochs=len(neural.loss_curve_),
                   training_loss=neural.loss_curve_, test_maps_per_group=256,
                   operator_rank=basis.shape[1])
    examples = {}
    cases = {}
    for label, seed in [("Inclusions", 7101), ("Gaussian fields", 7102)]:
        rng = np.random.default_rng(seed)
        truth = (inclusions(rng, 256) if label == "Inclusions" else
                 rng.normal(size=(256, N*N)) @ np.linalg.cholesky(K).T)
        data = truth@A.T + rng.normal(0, NOISE, (len(truth), len(A)))
        cases[label] = truth, data
        estimates = corrections(data@gain.T, linear, neural, basis)
        results[label] = evaluate(truth, data, estimates, A)
        examples[label] = {"Truth": truth[0], **{k: v[0] for k, v in estimates.items()
                                                 if not k.startswith("Linear")}}
    results["replications"] = {}
    for seed in (72, 73):
        rng = np.random.default_rng(7100+seed)
        train = inclusions(rng, 384)
        data = train@A.T + rng.normal(0, NOISE, (len(train), len(A)))
        linear, neural = fit(data@gain.T, train, seed)
        trial = {}
        for label, (truth, data) in cases.items():
            estimates = corrections(data@gain.T, linear, neural, basis)
            scores = evaluate(truth, data, estimates, A)
            trial[label] = {k: v["mean_rmse_m_s"] for k, v in scores.items()}
        results["replications"][str(seed)] = trial
    figure(examples)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
