"""Learn spatial modes by minimizing reconstruction loss through pulse-echo inference."""

import json
import numpy as np
import matplotlib.pyplot as plt
from learned_contrast import maps, op, cn, SIGMA, likelihood, OUT


def observe(g, v):
    n = len(v)
    a = op(v, g.integers(-1, 2, n))
    return (a @ cn(g, (n, 14, 1)))[..., 0] + SIGMA * cn(g, (n, 24))


def basis(v):
    return np.linalg.svd(v, full_matrices=False)[2]


def learn(x, v):
    # Reduced-rank least squares. The discarded residual is orthogonal to col(X).
    # All maps are mean-centered, so X has at most five independent columns.
    w = np.linalg.lstsq(x, v, rcond=1e-8)[0]
    return w, basis(x @ w)


def project(v, q, r):
    return v @ q[:r].T @ q[:r]


def banks(g):
    return [(maps(g, 32768), g.integers(-1, 2, 32768)) for _ in range(2)]


def means(y, bank):
    # Stream each independent bank with stable log-sum-exp weights.
    results = []
    for v, s in bank:
        mx = np.full((len(y), 1), -np.inf)
        den = np.zeros_like(mx)
        num = np.zeros((len(y), 6))
        for j in np.array_split(np.arange(len(v)), 64):
            ll = likelihood(op(v[j], s[j]), y)
            new = np.maximum(mx, ll.max(1, keepdims=True))
            w = np.exp(ll - new)
            factor = np.exp(mx - new)
            num = num * factor + w @ v[j]
            den = den * factor + w.sum(1, keepdims=True)
            mx = new
        results.append(num / den)
    return np.stack(results)


def main():
    g = np.random.default_rng(1284)
    v = maps(g, 1536)
    y = observe(g, v)
    x = means(y, banks(g)).mean(0)
    w, q = learn(x, v)
    pc = basis(v)
    print("Fitted", np.linalg.norm(w), flush=True)
    # Reuse the previous benchmark cases and candidate draws without fitting on them.
    test = np.random.default_rng(81)
    n = 96
    truth = np.vstack([maps(test, n), maps(test, n, True)])
    echo = observe(test, truth)
    est = means(echo, banks(test))
    models = {"Raw": est, "Calibrated": est @ w}
    for r in [2, 4]:
        models[f"PCA {r}"] = project(est @ w, pc, r)
        models[f"Risk {r}"] = project(est @ w, q, r)
    report = dict(
        training_cases=len(v),
        decoder=w.tolist(),
        modes=q[:4].tolist(),
        pca=pc[:4].tolist(),
        scores={},
    )
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, label, j in zip(
        ax, ["Inclusions", "Interfaces"], [slice(0, n), slice(n, None)]
    ):
        t = truth[j]
        ix = np.random.default_rng(192).integers(n, size=(4000, n))
        scores = {}
        losses = {}
        for name, u in models.items():
            a, b = u[:, j]
            losses[name] = np.mean(((a + b) / 2 - t) ** 2, axis=1)
            scores[name] = dict(
                rmse=float(np.sqrt(losses[name].mean())),
                replica=float(np.sqrt(np.mean((a - b) ** 2))),
            )
        delta = lambda a, b: np.sqrt(losses[a][ix].mean(1)) - np.sqrt(
            losses[b][ix].mean(1)
        )
        intervals = {
            a: np.quantile(delta(a, b), [0.025, 0.975]).tolist()
            for a, b in [
                ("Calibrated", "Raw"),
                ("Risk 2", "PCA 2"),
                ("Risk 4", "PCA 4"),
            ]
        }
        report["scores"][label] = dict(
            cases=n, metrics=scores, paired_delta_95=intervals
        )
        print(label, scores, intervals, flush=True)
        for i, (tag, c) in enumerate([("PCA", "#415e83"), ("Risk", "#087b6f")]):
            h = [scores[f"{tag} {r}"]["rmse"] for r in [2, 4]]
            bars = axis.bar(
                np.arange(2) + 0.36 * (i - 0.5),
                h,
                0.35,
                color=c,
                label="Map PCA" if i == 0 else "Inverse loss",
            )
            axis.bar_label(bars, fmt="%.2f", fontsize=9)
        axis.axhline(
            scores["Calibrated"]["rmse"],
            color="#b6522a",
            ls=":",
            label="Unrestricted decoder",
        )
        axis.set_xticks([0, 1], ["Two modes", "Four modes"])
        axis.set(
            title=label,
            ylabel="Map RMSE (m/s)",
            ylim=(0, 1.22 * max(a["rmse"] for a in scores.values())),
        )
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "risk.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig.savefig(OUT / "risk.png", dpi=150)


if __name__ == "__main__":
    main()
