"""Equal-budget pulse-echo inversion with smooth inclusions and planar boundaries."""

import json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from learned_contrast import X, Z, maps, op, likelihood, OUT
from inverse_basis import observe, banks

FAMILIES = ["Inclusions", "Tilted interfaces", "Curved interfaces"]
METHODS = ["Smooth", "Planar", "Mixture"]


def boundaries(g, n, curved=False):
    # Isotropic line prior and a separate curved test family, both in grid units.
    if curved:
        sign = g.choice([-1, 1], (n, 1))
        d = (
            Z
            - g.uniform(-0.4, 0.4, (n, 1))
            - g.uniform(-0.55, 0.55, (n, 1)) * X
            - sign * g.uniform(0.45, 0.95, (n, 1)) * (X**2 - 0.5)
        )
        width = 0.18
    else:
        theta = g.uniform(0, np.pi, (n, 1))
        d = X * np.cos(theta) + Z * np.sin(theta) - g.uniform(-0.7, 0.7, (n, 1))
        width = g.uniform(0.07, 0.32, (n, 1))
    v = np.tanh(d / width) * g.normal(0, 22, (n, 1))
    return v - v.mean(1, keepdims=True)


def summary(ll, v):
    p = softmax(ll, axis=1)
    return p @ v, 1 / np.sum(p * p, axis=1), p[:, len(v) // 2 :].sum(1)


def compare(y, bank, edges):
    def logweights(v, s):
        return np.column_stack(
            [
                likelihood(op(v[j], s[j]), y)
                for j in np.array_split(np.arange(len(v)), 64)
            ]
        )

    u, s = bank
    k = len(u) // 2
    a = logweights(u, s)
    b = logweights(edges, s)
    z = np.vstack([u[:k], edges[k:]])
    return {
        "Smooth": summary(a, u),
        "Half smooth": summary(a[:, :k], u[:k]),
        "Double mixture": summary(np.column_stack([a, b]), np.vstack([u, edges])),
        "Planar": summary(b, edges),
        "Mixture": summary(np.column_stack([a[:, :k], b[:, k:]]), z),
    }


def metrics(reps, v, sl):
    rows = {}
    errors = {}
    for method in METHODS + ["Half smooth", "Double mixture"]:
        (a, b), (e, f), (p, q) = zip(*(r[method] for r in reps))
        err = np.mean(((a[sl] + b[sl]) / 2 - v[sl]) ** 2, axis=1)
        errors[method] = err
        rows[method] = dict(
            rmse=float(np.sqrt(err.mean())),
            replica=float(np.sqrt(np.mean((a[sl] - b[sl]) ** 2))),
            median_ess=float(np.median(np.r_[e[sl], f[sl]])),
        )
        if method == "Mixture":
            rows[method].update(
                mean_planar_mass=float(np.mean((p[sl] + q[sl]) / 2)),
                planar_disagreement=float(np.abs(p[sl] - q[sl]).mean()),
            )
    n = len(err)
    j = np.random.default_rng(821).integers(n, size=(4000, n))
    delta = np.sqrt(errors["Mixture"][j].mean(1)) - np.sqrt(errors["Smooth"][j].mean(1))
    rows["paired_mixture_minus_smooth_95"] = np.quantile(delta, [0.025, 0.975]).tolist()
    for key, control in [("Mixture", "Half smooth"), ("Double mixture", "Smooth")]:
        d = np.sqrt(errors[key][j].mean(1)) - np.sqrt(errors[control][j].mean(1))
        rows[f"{key} minus {control} 95"] = np.quantile(d, [0.025, 0.975]).tolist()
    return rows


def main():
    g = np.random.default_rng(81)
    n = 96
    original = np.vstack([maps(g, n), maps(g, n, True)])
    echo = observe(g, original)
    old = banks(g)
    extra = np.random.default_rng(459)
    curved = boundaries(extra, n, True)
    v = np.vstack([original, curved])
    y = np.vstack([echo, observe(extra, curved)])
    reps = [compare(y, b, boundaries(extra, len(b[0]))) for b in old]
    previous = json.loads((OUT / "risk.json").read_text())["scores"]
    rows = {}
    for i, name in enumerate(FAMILIES):
        rows[name] = metrics(reps, v, slice(i * n, (i + 1) * n))
        print(name, rows[name], flush=True)
        if i < 2:
            expected = previous[["Inclusions", "Interfaces"][i]]["metrics"]["Raw"][
                "rmse"
            ]
            assert np.isclose(rows[name]["Smooth"]["rmse"], expected, atol=1e-6)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "mixture.json").write_text(
        json.dumps(
            dict(per_family=n, draws_per_replica=32768, replicas=2, scores=rows),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.6), layout="constrained")
    x = np.arange(3)
    for axis, metric, label in zip(
        ax, ["rmse", "replica"], ["A   Map RMSE (m/s)", "B   Replica RMS (m/s)"]
    ):
        for j, (name, c) in enumerate(zip(METHODS, ["#465e80", "#c2682e", "#05796e"])):
            axis.bar(
                x + 0.25 * (j - 1),
                [r[name][metric] for r in rows.values()],
                width=0.24,
                color=c,
                label=name,
            )
        axis.set_title(label)
    bars = ax[2].bar(
        x,
        [r["Mixture"]["mean_planar_mass"] for r in rows.values()],
        color="#05796e",
        width=0.56,
    )
    ax[2].bar_label(bars, fmt="%.2f")
    ax[2].axhline(0.5, color=".3", ls=":")
    ax[2].set(ylim=(0, 1), title="C   Posterior planar mass")
    for a in ax:
        a.set_xticks(x, ["Inclusions", "Tilted", "Curved"])
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(OUT / "mixture.png", dpi=156)


if __name__ == "__main__":
    main()
