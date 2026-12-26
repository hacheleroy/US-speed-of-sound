"""Spatial compression versus inverse error for unseen, off-basis speed maps."""

import json
import numpy as np
from scipy.special import softmax
import torch
from torch import nn
import matplotlib.pyplot as plt
from continuous_echo import design, cn, OUT, SIGMA
from two_modes import BASIS

X, Z = np.meshgrid([-1.0, 0.0, 1.0], [-0.5, 0.5])
X = X.ravel()
Z = Z.ravel()


def maps(g, n, shift=False):
    if shift:
        # Unseen family: tilted interfaces, with either sign of contrast.
        d = Z - g.uniform(-1, 1, (n, 1)) * X - g.uniform(-0.6, 0.6, (n, 1))
        v = np.tanh(d / 0.18) * g.normal(0, 22, (n, 1))
    else:
        v = np.zeros((n, 6))
        for _ in range(2):
            u = (X - g.uniform(-1, 1, (n, 1))) / g.uniform(0.42, 1.05, (n, 1))
            w = (Z - g.uniform(-0.5, 0.5, (n, 1))) / g.uniform(0.4, 0.96, (n, 1))
            v += g.normal(0, 40, (n, 1)) * np.exp(-0.5 * (u * u + w * w))
    return v - v.mean(1, keepdims=True)


def subspace(b):
    q = np.linalg.qr(b.T)[0]
    return lambda v: v @ q @ q.T


def train(v):
    _, _, vec = np.linalg.svd(v, full_matrices=False)
    torch.manual_seed(127)
    net = nn.Sequential(
        nn.Linear(6, 32),
        nn.SiLU(),
        nn.Linear(32, 2),
        nn.Linear(2, 32),
        nn.SiLU(),
        nn.Linear(32, 6),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x = torch.Tensor(v / 20)
    for _ in range(60):
        for j in torch.randperm(len(x)).split(256):
            loss = (net(x[j]) - x[j]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def ae(a):
        u = net(torch.Tensor(a / 20)).double().numpy() * 20
        return u - u.mean(1, keepdims=True)

    return {
        "Prescribed": subspace(BASIS),
        "PCA 2": subspace(vec[:2]),
        "AE 2": ae,
        "PCA 4": subspace(vec[:4]),
        "Full": lambda a: a,
    }


def op(v, slope):
    return design(np.column_stack((v / 22, np.zeros(len(v)), slope)))


def likelihood(A, y):
    # Complex Gaussian sufficient statistic after integrating over 14 reflectors.
    C = A @ A.conj().transpose(0, 2, 1) + SIGMA**2 * np.eye(A.shape[1])
    yy = (y.conj()[:, :, None] * y[:, None, :]).reshape(len(y), -1)
    return -(yy @ np.linalg.inv(C).reshape(len(A), -1).T).real - np.linalg.slogdet(C)[1]


def infer(v, slope, y):
    ll = np.column_stack(
        [
            likelihood(op(v[j], slope[j]), y)
            for j in np.array_split(np.arange(len(v)), (len(v) + 511) // 512)
        ]
    )
    p = softmax(ll, axis=1)
    return p @ v, 1 / (p * p).sum(1)


def experiment():
    nets = train(maps(np.random.default_rng(77), 8192))
    g = np.random.default_rng(81)
    n = 96
    truth = np.vstack([maps(g, n), maps(g, n, True)])
    y = (op(truth, g.integers(-1, 2, len(truth))) @ cn(g, (len(truth), 14, 1)))[
        ..., 0
    ] + SIGMA * cn(g, (len(truth), 24))
    banks = [(maps(g, 32768), g.integers(-1, 2, 32768)) for _ in range(2)]
    out = {}
    rmse = lambda x: float(np.sqrt(np.mean(x * x)))
    for key, fn in nets.items():
        a, b = [infer(fn(bank), s, y) for bank, s in banks]
        est = (a[0] + b[0]) / 2
        out[key] = (fn(truth), est, a[0] - b[0], np.minimum(a[1], b[1]))
        print(key, rmse(fn(truth) - truth), rmse(est - truth), flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    report = {}
    for axis, label, idx in zip(
        ax, ["Inclusions", "Interfaces"], [slice(0, n), slice(n, None)]
    ):
        t = truth[idx]
        rows = {}
        ix = np.random.default_rng(531).integers(n, size=(4000, n))
        flat = np.sqrt((t[ix] ** 2).mean((1, 2)))
        for key, (projection, p, d, e) in out.items():
            error = p[idx] - t
            delta = np.sqrt((error[ix] ** 2).mean((1, 2))) - flat
            rows[key] = dict(
                representation=rmse(projection[idx] - t),
                reconstruction=rmse(error),
                replica=rmse(d[idx]),
                median_min_ess=float(np.median(e[idx])),
                difference_to_flat_95=np.quantile(delta, [0.025, 0.975]).tolist(),
            )
        report[label] = dict(flat=rmse(t), cases=n, models=rows)
        for i, (metric, c, title) in enumerate(
            [
                ("representation", "#4d698c", "Compression only"),
                ("reconstruction", "#0c7d70", "Inversion"),
            ]
        ):
            axis.bar(
                np.arange(5) + 0.37 * (i - 0.5),
                [r[metric] for r in rows.values()],
                0.36,
                label=title,
                color=c,
            )
        axis.axhline(rmse(t), ls=":", color="#b6522a", label="Flat map")
        axis.set_xticks(np.arange(5), rows.keys(), rotation=25, ha="right")
        axis.set(title=label, ylabel="Map RMSE (m/s)")
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "compression.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig.savefig(OUT / "compression.png", dpi=150)


if __name__ == "__main__":
    experiment()
