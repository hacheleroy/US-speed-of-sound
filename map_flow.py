"""Learn a flow prior in the five-dimensional mean-free space, then invert echoes."""

import json
import numpy as np
from scipy.linalg import helmert
from scipy.special import softmax
import torch
from torch import nn
import matplotlib.pyplot as plt
from mixture_prior import (
    OUT,
    FAMILIES,
    boundaries,
    maps,
    op,
    likelihood,
    observe,
    banks,
)

H = helmert(6)
POWERS = (0.0, 0.25, 0.5, 1.0)
MODELS = ["Gaussian", "Mixture", "Flow"]


def train(samples, seed=421, steps=4000):
    torch.manual_seed(seed)
    x = torch.Tensor(samples @ H.T / 20)
    model = nn.Sequential(
        nn.Linear(6, 80),
        nn.SiLU(),
        nn.Linear(80, 80),
        nn.SiLU(),
        nn.Linear(80, 80),
        nn.SiLU(),
        nn.Linear(80, 5),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for i in range(steps):
        if i == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0004
        a = x[torch.randint(len(x), (512,))]
        z = torch.randn_like(a)
        t = torch.rand(len(a), 1)
        v = model(torch.cat([z + t * (a - z), t], 1))
        loss = (v - (a - z)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def generate(model, z, steps=32):
    def field(x, t):
        return model(torch.cat([x, torch.full_like(x[:, :1], t)], 1))

    out = []
    for x in torch.Tensor(z).split(4096):
        for j in range(steps):
            mid = x + field(x, j / steps) / (2 * steps)
            x = x + field(mid, (j + 0.5) / steps) / steps
        out.append(x)
    return torch.cat(out).double().numpy() @ H * 20


def posterior(ll, v, power):
    w = softmax(ll * power, axis=1)
    return w @ v, 1 / (w * w).sum(1)


def infer(v, s, y):
    ll = np.column_stack(
        [likelihood(op(v[j], s[j]), y) for j in np.array_split(np.arange(len(v)), 64)]
    )
    return {p: posterior(ll, v, p) for p in POWERS}


def data():
    g = np.random.default_rng(81)
    base = np.vstack([maps(g, 96), maps(g, 96, True)])
    echo = observe(g, base)
    old = banks(g)
    q = np.random.default_rng(459)
    curved = boundaries(q, 96, True)
    y = np.vstack([echo, observe(q, curved)])
    return (
        np.vstack([base, curved]),
        y,
        [(np.vstack([u[:16384], boundaries(q, len(u))[16384:]]), s) for u, s in old],
    )


def summarize(reps, truth):
    results = {}
    for i, name in enumerate(FAMILIES):
        sl = slice(96 * i, 96 * (i + 1))
        scores = {}
        losses = {}
        for tag in MODELS:
            row = {}
            for power in POWERS:
                (a, e), (b, f) = [r[tag][power] for r in reps]
                loss = (((a[sl] + b[sl]) / 2 - truth[sl]) ** 2).mean(1)
                losses[tag, power] = loss
                row[power] = dict(
                    rmse=float(np.sqrt(loss.mean())),
                    replica=float(np.sqrt(((a[sl] - b[sl]) ** 2).mean())),
                    median_ess=float(np.median(np.r_[e[sl], f[sl]])),
                )
            scores[tag] = row
        ix = np.random.default_rng(821).integers(96, size=(4000, 96))

        def interval(a, b):
            diff = np.sqrt(losses[a][ix].mean(1)) - np.sqrt(losses[b][ix].mean(1))
            return np.quantile(diff, [0.025, 0.975]).tolist()

        scores["flow_minus_mixture95"] = interval(("Flow", 1.0), ("Mixture", 1.0))
        scores["half_minus_full_flow95"] = interval(("Flow", 0.5), ("Flow", 1.0))
        results[name] = scores
    return results


def main():
    g = np.random.default_rng(3434)
    training = np.vstack([maps(g, 16384), boundaries(g, 16384)])
    model = train(training)
    shift = (training @ H.T).mean(0)
    L = np.linalg.cholesky(np.cov(training @ H.T, rowvar=False))
    truth, y, draws = data()
    reps = []
    for v, s in draws:
        z = g.normal(size=(len(v), 5))
        generated = generate(model, z)
        check = generate(model, z[:512], 64)
        print(
            "integration", np.sqrt(((generated[:512] - check) ** 2).mean()), flush=True
        )
        bank = {"Gaussian": (z @ L.T + shift) @ H, "Mixture": v, "Flow": generated}
        reps.append({tag: infer(b, s, y) for tag, b in bank.items()})
    rows = summarize(reps, truth)
    previous = json.loads((OUT / "mixture.json").read_text())["scores"]
    for name, row in rows.items():
        assert np.isclose(
            row["Mixture"][1.0]["rmse"], previous[name]["Mixture"]["rmse"]
        )
        print(
            name,
            {tag: [round(row[tag][k]["rmse"], 3) for k in POWERS] for tag in MODELS},
            flush=True,
        )
    (OUT / "map_flow.json").write_text(
        json.dumps(
            dict(train=len(training), replicas=2, candidates=32768, scores=rows),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    fig, ax = plt.subplots(
        1, 3, figsize=(10.7, 3.55), layout="constrained", sharey=True
    )
    for a, (key, row) in zip(ax, rows.items()):
        for tag, c, marker in zip(
            MODELS, ["#465e80", "#bd692f", "#00796b"], ["o", "s", "D"]
        ):
            a.plot(
                POWERS,
                [row[tag][p]["rmse"] for p in POWERS],
                marker=marker,
                color=c,
                label=tag,
            )
        a.set(title=key, xticks=POWERS, xlabel="Likelihood exponent")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Map RMSE (m/s)")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False
    )
    fig.savefig(OUT / "map_flow.png", dpi=152)


if __name__ == "__main__":
    main()
