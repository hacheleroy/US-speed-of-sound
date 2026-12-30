"""Joint speed posterior for paired RF acquisitions with common delay and clutter."""

import json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from map_posterior import (
    paired,
    paired_cache,
    calibration,
    calibration_cache,
    pack,
    rotate,
    TAU,
    D,
    OUT,
    TRAIN,
    LAYOUTS,
    coords,
    weights,
    fields,
    learn,
    compile_solver,
    pulse,
    generate,
    simulate_all,
    expansion,
    Posterior,
    Gaussian,
)
from map_posterior import intervals
from channel_response import channels, normalize, HIDDEN


def change_prior(f, delta):
    z = f.encode(delta + f.offset)
    cov = z.T @ z / len(z)
    return 0.8 * cov + 0.2 * np.eye(len(cov)) * np.trace(cov) / len(cov)


def correlation(root, f, model):
    # Residual inner products after whitening, on training pairs only.
    a = b = c = 0.0
    for name in TRAIN:
        op = model(name)
        (minus, plus), d, delta = paired(root, name, False)
        bg = np.repeat(fields()[28:36].reshape(8, -1), 2, 0)
        e = []
        for sign, x in zip([-1, 1], [minus, plus]):
            r = pack(rotate(x, d)) - op.m - f.encode(bg + sign * delta / 2) @ op.b
            e.append(np.linalg.solve(np.linalg.cholesky(op.c[:D, :D]), r[:, :D].T))
        a += np.sum(e[0] * e[1])
        b += np.sum(e[0] ** 2)
        c += np.sum(e[1] ** 2)
    return float(np.clip(a / np.sqrt(b * c), 0, 0.99)), change_prior(f, delta)


def conditional(u, b, c, prior):
    cross = prior @ b
    g = Gaussian(c + b.T @ cross)
    gain = g.precision @ cross.T
    sigma = prior - cross @ gain
    return g.logp(u), u @ gain, 0.5 * (sigma + sigma.T)


def joint(op, xs, prior, rho, mid_scale=1.0):
    if not 0 <= rho < 1:
        raise ValueError("invalid common fraction")
    u, v = [np.stack([pack(rotate(x, d))[:, :D] for d in TAU], 1) for x in xs]
    b = op.b[:, :D]
    c = op.c[:D, :D]
    # Orthogonal sum and difference likelihoods share the same delay index.
    a, mid, cm = conditional(
        (u + v) / 2 - op.m[:D], b, (1 + rho) * c / 2, mid_scale * np.eye(len(b))
    )
    h, diff, cd = conditional(v - u, b, 2 * (1 - rho) * c, prior)
    return softmax(a + h, axis=1), mid, cm, diff, cd


def draw(law, seed, number=4096):
    w, m, cm, d, cd = law
    r = np.random.default_rng(seed)
    j = np.stack([r.choice(len(p), number, p=p) for p in w])

    def sample(loc, cov):
        return (
            loc[np.arange(len(w))[:, None], j]
            + r.normal(size=(len(w), number, len(cov))) @ np.linalg.cholesky(cov).T
        )

    center = sample(m, cm)
    change = sample(d, cd)
    return center - change / 2, center + change / 2


def stress(root, half):
    # A second noise realization for the positive scan. Same electronics and delay.
    raw = []
    base = np.load(root / "rf72_Unseen_-1.npy")[0]
    with tempfile.TemporaryDirectory() as folder:
        solver = compile_solver(folder)
        for sign in (-1, 1):
            values = []
            for j in range(8, 14):
                path = root / (
                    f"half76_{j}_{sign}.npy"
                    if half
                    else f"pair74_Unseen_{j}_{sign}.npy"
                )
                if half and not path.exists():
                    np.save(
                        path, pulse(solver, j, "Unseen", sign * 0.5, background=166 + j)
                    )
                values.append(np.load(path)[1:] - base)
            raw.append(np.stack(values).reshape(-1, 4, 8, 12))
    _, d, delta = paired(root, "Unseen", True)
    r = np.random.default_rng(745)
    np.testing.assert_array_equal(d, r.uniform(-0.45, 0.45, len(d)))
    snr = r.uniform(5, 30, len(d))
    rng = np.random.default_rng(747)
    response = channels(len(d), rng)
    xs = []
    for a in raw:
        x = rotate(a, -d) * response
        scale = np.sqrt(np.mean(abs(x[:, ~HIDDEN]) ** 2, axis=(1, 2))) * 10 ** (
            -snr / 20
        )
        noise = (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)) / np.sqrt(2)
        xs.append(normalize(x + noise * scale[:, None, None, None]))
    return xs, d, delta


def score(f, delta, z, truth):
    # delta is the 60 m/s reference shape even in the half-amplitude stress test.
    t = delta / 60
    proj = (t @ f.basis.T) / (t * t).sum(1, keepdims=True)
    a = np.einsum("bsk,bk->bs", z, proj)
    lo, hi = np.quantile(a, [0.05, 0.95], axis=1)
    n = a.shape[1]
    crps = (
        np.abs(a - truth).mean(1)
        - (np.sort(a) * (2 * np.arange(n) + 1 - n)).sum(1) / n**2
    )
    return np.stack([lo, a.mean(1), hi, crps], axis=1)


def summarize(a, truth, pad):
    err = np.maximum(a[:, 0] - truth, truth - a[:, 2])
    return dict(
        intervals=a.tolist(),
        rmse=float(np.sqrt(np.mean((a[:, 1] - truth) ** 2))),
        crps=float(a[:, 3].mean()),
        width=float((a[:, 2] - a[:, 0]).mean()),
        covered=int((err <= 0).sum()),
        both=int((err.reshape(-1, 2) <= 0).all(1).sum()),
        expanded=int((err.reshape(-1, 2) <= pad).all(1).sum()),
    )


def run(root):
    generate(root, True)
    simulate_all(root)
    paired_cache(root)
    calibration_cache(root)
    evaluate(root)


def evaluate(root):
    f, operator = learn(root)
    bank = np.stack([coords(k) for k in TRAIN])
    model = lambda n: operator(weights(coords(n), bank))
    rho, prior = correlation(root, f, model)
    print("rho", rho)
    codes = f.encode(fields()[:64].reshape(64, -1))
    result = dict(rho=rho, prior=prior.tolist(), cases={}, padding={})
    for j, key in enumerate(["Calibration", *LAYOUTS, "NewNoise", "Half"]):
        name = key if key in LAYOUTS else ("Linear" if j == 0 else "Unseen")
        xs, _, delta = (
            calibration(root)
            if j == 0
            else (
                paired(root, name, True)
                if key in LAYOUTS
                else stress(root, key == "Half")
            )
        )
        op = model(name)
        truth = 30 if key == "Half" else 60
        seed = 753 + j
        product = Posterior(op, codes, 0.5)
        _, samples, _ = product.infer(np.concatenate(xs), draws=4096, seed=seed)
        neg, pos = np.split(samples, 2)
        out = {}
        for tag in ["Product", "Gaussian", "Delay", "Common", "Shared"]:
            if tag == "Gaussian":
                neg, pos = np.split(
                    Posterior(op, codes, 1).infer(
                        np.concatenate(xs), draws=4096, seed=seed
                    )[1],
                    2,
                )
            elif tag != "Product":
                law = (
                    joint(op, xs, 2 * np.eye(len(prior)), 0, 0.5)
                    if tag == "Delay"
                    else joint(op, xs, prior, 0 if tag == "Common" else rho)
                )
                neg, pos = draw(law, seed)
            a = score(f, delta, pos - neg, truth)
            if tag == "Product" and truth == 60:
                old = intervals(product, f, (xs, None, delta), seed)
                np.testing.assert_allclose(
                    a[:, [0, 2, 3]], old[:, [0, 2, 3]], atol=1e-8
                )
            if j == 0:
                result["padding"][tag] = expansion(a)
            out[tag] = summarize(a, truth, result["padding"][tag])
            print(
                key,
                tag,
                *(
                    round(out[tag][k], 3)
                    for k in ["rmse", "crps", "width", "covered", "both", "expanded"]
                ),
            )
        result["cases"][key] = out
    print(result["padding"])
    (OUT / "paired_posterior.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(obj):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(["Product", "Common", "Shared"], ["#687b9a", "#b47648", "#007867"])
    ):
        for b, k, title in zip(
            ax,
            ["crps", "width", "covered"],
            ["Local CRPS (m/s)", "90% width (m/s)", "Covered contrasts (of 12)"],
        ):
            vals = [obj["cases"][n][tag][k] for n in ["Unseen", "NewNoise", "Half"]]
            b.bar(np.arange(3) + 0.24 * (j - 1), vals, 0.23, color=c, label=tag)
            b.set(
                xticks=range(3),
                xticklabels=["Matched", "Fresh noise", "Half + fresh"],
                title=title,
            )
            b.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(10.8, color="#333333", ls="--", lw=1)
    ax[2].set_ylim(0, 12.5)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "paired_posterior.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
