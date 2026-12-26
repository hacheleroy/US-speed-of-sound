"""Paired prior sampling and sequential tempering with the same inclusion prior."""

import json
import numpy as np
from scipy.special import ndtr, softmax
import matplotlib.pyplot as plt
from learned_contrast import X, Z, op, likelihood
from inverse_basis import OUT, observe, maps, banks
from continuous_echo import collapse


def decode(u):
    # Push independent normals through the exact generative inclusion prior.
    x, z, a, b, amp = u.reshape(len(u), 2, 5).transpose(2, 0, 1)
    dx = (X - (2 * ndtr(x) - 1)[..., None]) / (0.42 + 0.63 * ndtr(a))[..., None]
    dz = (Z - (ndtr(z) - 0.5)[..., None]) / (0.4 + 0.56 * ndtr(b))[..., None]
    v = (40 * amp[..., None] * np.exp(-0.5 * (dx**2 + dz**2))).sum(1)
    return v - v.mean(1, keepdims=True)


def summaries(v, s, w):
    # Six regions defined by the largest absolute contrast, plus timing class.
    index = abs(v).argmax(1)
    return w @ v, w @ np.eye(6)[index], w @ np.eye(3)[s + 1]


def prior(bank, y):
    v, s = bank
    ll = np.column_stack(
        [likelihood(op(v[j], s[j]), y) for j in np.array_split(np.arange(len(v)), 64)]
    )
    w = softmax(ll, axis=1)
    return summaries(v, s, w)


def temper(y, seed, n=512, wide=False):
    g = np.random.default_rng(seed)
    u = g.normal(size=(n, 10))
    s = g.integers(-1, 2, n)
    density = lambda u, s: collapse(op(decode(u), s), y)[0]
    lp = density(u, s)
    parent = np.arange(n)
    beta = 0.0
    acceptance = []
    levels = 7 if wide else 21
    for b in (np.arange(1, levels + 1) / levels) ** 2:
        w = softmax((b - beta) * lp)
        cdf = w.cumsum()
        cdf[-1] = 1.0
        j = g.permutation(np.searchsorted(cdf, (np.arange(n) + g.random()) / n))
        u, s, lp, parent = u[j], s[j], lp[j], parent[j]
        for step in ((0.09,) if wide else (0.38, 0.09, 0.019)):
            v = np.sqrt(1 - step**2) * u + step * g.normal(size=u.shape)
            q = np.where(g.random(n) < 0.3, g.integers(-1, 2, n), s)
            # Both proposals preserve their priors. Only the tempered likelihood enters.
            l = density(v, q)
            accept = np.log(g.random(n)) < b * (l - lp)
            u[accept], s[accept], lp[accept] = v[accept], q[accept], l[accept]
            acceptance.append(accept.mean())
        beta = b
    return (
        summaries(decode(u), s, np.ones(n) / n),
        len(np.unique(parent)),
        np.mean(np.reshape(acceptance, (levels, -1)), axis=0),
    )


def metrics(reps, v):
    (a, b), (p, q), (r, s) = zip(*reps)
    center = (a + b) / 2
    loss = np.mean((center - v) ** 2, axis=1)
    delta = np.mean((a - b) ** 2, axis=1)
    target = np.eye(6)[abs(v).argmax(1)]
    return (
        dict(
            rmse=float(np.sqrt(loss.mean())),
            replica=float(np.sqrt(delta.mean())),
            peak_tv=float(abs(p - q).sum(1).mean() / 2),
            delay_tv=float(abs(r - s).sum(1).mean() / 2),
            peak_brier=float((((p + q) / 2 - target) ** 2).sum(1).mean()),
        ),
        loss,
        delta,
    )


def main():
    g = np.random.default_rng(81)
    truth = np.vstack([maps(g, 96), maps(g, 96, True)])
    echo = observe(g, truth)
    # First 16 cases of each family, fixed before running either sampler.
    idx = np.r_[0:16, 96:112]
    truth, y = truth[idx], echo[idx]
    ref = [prior(bank, y) for bank in banks(g)]
    out = []
    family = []
    rates = []
    for seed in [433, 722]:
        arr = []
        for i, obs in enumerate(y):
            z, k, r = temper(obs, seed * 100 + i)
            arr.append(z)
            family.append(k)
            rates.append(r)
            if i % 4 == 3:
                print("replica", seed, i + 1, "of", len(y), flush=True)
        out.append(tuple(map(np.stack, zip(*arr))))
    rows = {}
    for name, j in [
        ("Inclusions", slice(0, 16)),
        ("Interfaces", slice(16, 32)),
        ("Combined", slice(None)),
    ]:
        results = []
        row = {}
        for method, r in [("Prior", ref), ("Tempered", out)]:
            v = [tuple(a[j] for a in rep) for rep in r]
            row[method], l, d = metrics(v, truth[j])
            results.append((l, d))
        ix = np.random.default_rng(775).integers(len(l), size=(4000, len(l)))
        for key, (a, b) in zip(["rmse", "replica"], zip(*results)):
            q = np.sqrt(b[ix].mean(1)) - np.sqrt(a[ix].mean(1))
            row[key + "_delta95"] = np.quantile(q, [0.025, 0.975]).tolist()
        rows[name] = row
        print(name, row, flush=True)
    report = dict(
        cases=idx.tolist(),
        evaluations_per_case=32768,
        replicas=2,
        median_surviving_ancestors=float(np.median(family)),
        acceptance=np.mean(rates, axis=0).tolist(),
        scores=rows,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "tempered.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    names = ["Inclusions", "Interfaces"]
    for axis, key, title, unit in zip(
        ax,
        ["rmse", "replica", "peak_tv"],
        ["A   Reconstruction", "B   Replica disagreement", "C   Peak location"],
        ["RMSE (m/s)", "RMS (m/s)", "Mean total variation"],
    ):
        for i, (tag, c) in enumerate([("Prior", "#445b82"), ("Tempered", "#097a6c")]):
            bars = axis.bar(
                np.arange(2) + 0.36 * (i - 0.5),
                [rows[k][tag][key] for k in names],
                0.35,
                color=c,
                label=tag,
            )
            axis.bar_label(bars, fmt="%.2f", fontsize=9)
        axis.set_xticks(np.arange(2), names)
        axis.set(title=title, ylabel=unit, ylim=(0, axis.get_ylim()[1] * 1.18))
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False
    )
    fig.savefig(OUT / "tempered.png", dpi=150)


if __name__ == "__main__":
    main()
