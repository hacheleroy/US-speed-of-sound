"""Matched likelihood budgets on a 4 by 6 grid. New echoes from reference maps."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.special import softmax
from scipy.linalg import helmert
import torch
from torch import nn
import matplotlib.pyplot as plt
from continuous_echo import POINTS, PAIRS, FREQ, SIGMA, cn, collapse, OUT

H = helmert(24)
N = 128
BETAS = (np.arange(1, 13) / 12) ** 2


def rays():
    a = np.zeros((8, 14, 24))
    for i, pair in enumerate(PAIRS):
        for j, (x, z) in enumerate(POINTS):
            for u in pair:
                cuts = np.r_[0, 1, np.arange(1, 4) * 6.5 / z]
                if x != u:
                    cuts = np.r_[cuts, (np.arange(-8, 9, 4) - u) / (x - u)]
                cuts = np.unique(cuts.clip(0, 1))
                t = (cuts[1:] + cuts[:-1]) / 2
                k = ((u + (x - u) * t + 12) // 4).astype(int) + 6 * (
                    t * z // 6.5
                ).astype(int)
                np.add.at(a[i, j], k, np.hypot(x - u, z) * np.diff(cuts))
    return a


D = rays()


def design(v, d):
    t = ((1000 / (1540 + v)) @ D.reshape(-1, 24).T).reshape(-1, 8, 14)
    t += 0.020 * d[:, None, None] * PAIRS.mean(1)[None, :, None] / 11
    return np.exp(-2j * np.pi * t[:, :, None, :] * FREQ[None, None, :, None]).reshape(
        -1, 24, 14
    ) / np.sqrt(14)


def project(v):
    q = v.reshape(-1, 2, 2, 3, 2).mean((2, 4))
    return q.repeat(2, 1).repeat(2, 2).reshape(-1, 24)


def synthetic(g, n):
    z, x = np.mgrid[-0.75:1:0.5, -5 / 6 : 1 : 1 / 3].reshape(2, 24)

    def u(a, b):
        return g.uniform(a, b, (n, 1))

    v = 0
    for _ in range(2):
        r = ((x - u(-1, 1)) / u(0.2, 0.8)) ** 2 + ((z - u(-1, 1)) / u(0.2, 0.8)) ** 2
        v = v + g.normal(0, 45, (n, 1)) * np.exp(-r / 2)
    j = n // 2
    phi = u(0, np.pi)
    line = np.cos(phi) * x + np.sin(phi) * z - u(-0.7, 0.7)
    v[j:] = (g.normal(0, 24, (n, 1)) * np.tanh(line / u(0.05, 0.3)))[j:]
    return v - v.mean(1, keepdims=True)


def reference(a):
    # Central 120 beams and first 320 depth indices in the sector grid.
    # Rescale the contrast pattern onto a Cartesian test phantom.
    v = a[:320, 4:124].reshape(4, 80, 6, 20).mean((1, 3), dtype=float).ravel()
    return v - v.mean()


def fit():
    torch.manual_seed(428)
    x = torch.Tensor(synthetic(np.random.default_rng(428), 32768) @ H.T / 20)
    net = nn.Sequential(
        nn.Linear(24, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, 23),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for i in range(3500):
        if i == 2800:
            opt.param_groups[0]["lr"] = 0.0004
        y = x[torch.randint(len(x), (512,))]
        z = torch.randn_like(y)
        t = torch.rand(len(y), 1)
        loss = (net(torch.cat([z + t * (y - z), t], 1)) - (y - z)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def decode(net, z, coarse=False, steps=12):
    x = torch.Tensor(z[:, :23])

    def v(x, t):
        return net(torch.cat((x, torch.full_like(x[:, :1], t)), 1))

    for i in range(steps):
        mid = x + v(x, i / steps) / (2 * steps)
        x = x + v(mid, (i + 0.5) / steps) / steps
    a = x.numpy() @ H * 20
    return project(a) if coarse else a


def evaluate(net, u, y, coarse):
    if isinstance(net, tuple):
        flow, mu, scale = net
        v = mu + scale * decode(flow, u, coarse)
    else:
        v = decode(net, u, coarse)
    return v, collapse(design(v, u[:, -1]), y)[0]


def infer(net, y, seed, smc, coarse=False):
    g = np.random.default_rng(seed)
    n = N if smc else N * (1 + 2 * len(BETAS))
    u = g.normal(size=(n, 24))
    v, l = evaluate(net, u, y, coarse)
    if not smc:
        w = softmax(l)
        return w @ v, dict(ess=float(1 / (w @ w)))
    prev = 0
    ancestors = np.arange(n)
    accept = []
    for beta in BETAS:
        w = softmax((beta - prev) * l)
        idx = np.searchsorted(w.cumsum(), (np.arange(n) + g.random()) / n).clip(
            max=n - 1
        )
        u, v, l, ancestors = (x[idx] for x in (u, v, l, ancestors))
        for a in [0.48, 0.16]:
            # Gaussian-reversible proposal in latent space, including delay slope.
            trial = np.sqrt(1 - a * a) * u + a * g.normal(size=u.shape)
            vt, lt = evaluate(net, trial, y, coarse)
            ok = np.log(g.random(n)) < beta * (lt - l)
            accept.append(ok.mean())
            u[ok], v[ok], l[ok] = trial[ok], vt[ok], lt[ok]
        prev = beta
    return v.mean(0), dict(
        ancestors=len(np.unique(ancestors)), accept=float(np.mean(accept))
    )


def run():
    g = np.random.default_rng(429)
    net = fit()
    from unc_maps import FILES

    truth = np.vstack(
        [
            synthetic(g, 12),
            [reference(np.load(Path("unc_cache") / (k + ".npy"))) for k in FILES],
        ]
    )
    A = design(truth, g.normal(size=len(truth)))
    y = (A @ cn(g, (len(A), 14, 1))).squeeze(-1) + SIGMA * cn(g, (len(A), 24))
    z = g.normal(size=(512, 24))
    print(
        "integration",
        np.sqrt(np.mean((decode(net, z) - decode(net, z, steps=24)) ** 2)),
        flush=True,
    )
    np.save("fine_truth.npy", truth)
    for tag in ["IS24", "SMC6", "SMC24"]:
        out = []
        for i, obs in enumerate(y):
            out.append(
                [
                    infer(net, obs, 8300 + 2 * i + j, tag != "IS24", tag == "SMC6")
                    for j in range(2)
                ]
            )
            print(tag, i, flush=True)
        np.save("fine_" + tag + ".npy", np.array([[a for a, b in row] for row in out]))
        Path("diag_" + tag + ".json").write_text(
            json.dumps([[b for a, b in row] for row in out])
        )


if __name__ == "__main__":
    run()
