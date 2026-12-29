"""A neural Gaussian reflectivity prior integrated in the calibrated Born likelihood."""

import json
import numpy as np
from scipy.special import softmax
from scipy.linalg import cho_solve
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from wave_prior import C, H, ROI, OUT, LEVELS, basis, fit_kernel, smooth, real, maps
from joint_bmode import metrics
from rf_posterior import generate

SHAPE = (43, 73)


def mlp():
    return nn.Sequential(
        nn.Linear(2, 24),
        nn.Tanh(),
        nn.Linear(24, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
        nn.Softplus(),
    )


def grid(h, w):
    return torch.stack(
        torch.meshgrid(
            torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
        ),
        -1,
    )


def train(q, seed):
    # q(x)=a_theta(x) sum_r k_phi(r) z(x-r), with independent N(0,1) innovations.
    # Fit the envelope to training energy and the kernel to spatial correlations.
    torch.manual_seed(seed)
    q = torch.Tensor(q)
    xy = grid(*SHAPE)
    radius = 6
    delta = grid(13, 13)
    # Symmetric kernel keeps the adjoint simple. Anisotropy is allowed.
    xy2 = delta.square()
    amp, kern = mlp(), mlp()
    optimizer = torch.optim.Adam([*amp.parameters(), *kern.parameters()], lr=0.012)
    power = q.square().mean(0)
    scale = power.mean().sqrt()
    corr = []
    for i in range(-radius, radius + 1):
        for j in range(-radius, radius + 1):
            u = q[:, radius:-radius, radius:-radius]
            v = q[
                :,
                radius + i : SHAPE[0] - radius + i,
                radius + j : SHAPE[1] - radius + j,
            ]
            corr.append((u * v).mean() / (u.square().mean() * v.square().mean()).sqrt())
    corr = torch.stack(corr).reshape(13, 13)
    curve = []
    for step in range(600):
        sd = amp(xy).squeeze(-1)
        k = kern(xy2).squeeze(-1)
        k = k / k.norm()
        rho = F.conv2d(k[None, None], k[None, None], padding=6)[0, 0]
        loss = (sd - power.sqrt() / scale).square().mean() + 10 * (
            rho - corr
        ).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            curve.append(loss.item())
    return (
        (sd * scale).detach().numpy().astype(float),
        k.detach().numpy().astype(float),
        curve,
    )


def conv(a, k):
    return fftconvolve(
        a.reshape(-1, *SHAPE), k[None], mode="same", axes=(1, 2)
    ).reshape(a.shape)


def neural(a, sd, k, adjoint=False):
    # Apply the generator L or its transpose, including finite-domain boundaries.
    sd = sd.ravel()
    return conv(a * sd, k[::-1, ::-1]) if adjoint else conv(a, k) * sd


def posterior(B, y):
    # B=G L. Return exact log evidence up to a shared constant and conditional
    # innovation means without constructing a dense image covariance.
    L = np.linalg.cholesky(np.eye(len(B)) + B @ B.T)
    sol = cho_solve((L, True), y.T).T
    return -0.5 * (sol * y).sum(1) - np.log(L.diagonal()).sum(), sol @ B


def predict(G, Y, operator):
    vals = [posterior(operator(g, True), Y) for g in G]
    ll = np.stack([r[0] for r in vals], 1)
    p = softmax(ll, 1)
    m = np.einsum("nk,nkp->np", p, np.stack([r[1] for r in vals], 1))
    return p, operator(m, False)


def calibrated(op, obs, q, idx):
    # Same three bands, noise whitening and known contrast as joint_bmode.
    fit = np.stack([op[i] @ v for i, v in zip(idx[:60], q[:60])])
    gain = (fit.conj() * obs[:60]).sum((0, 2)) / (abs(fit) ** 2).sum((0, 2))
    noise = np.sqrt(np.mean(abs(obs[:60] - gain[:, None] * fit) ** 2, axis=(0, 2)) / 2)
    a = op * (gain / noise)[None, :, None, None]
    G = np.concatenate(
        [
            a.real.reshape(len(C), -1, q.shape[1]),
            a.imag.reshape(len(C), -1, q.shape[1]),
        ],
        1,
    )
    return G, real(obs / noise[:, None])


def run():
    torch.set_num_threads(1)
    raw = generate("rf_cache", 120)
    fields = (
        raw[..., [15, 20, 25]]
        .transpose(0, 1, 4, 2, 3)
        .reshape(120, 2, 3, 32)
        .astype(complex)
    )
    Q = np.array([maps(H, 5500 + i)[2][ROI] for i in range(120)])
    q = Q.reshape(120, -1)
    idx = np.arange(120) % len(C)
    sd, k, curve = train(Q[:60], 581)
    width = fit_kernel(Q[:60])
    base = np.sqrt(np.mean(q[:60] ** 2))
    # Spatial variability alone with the earlier analytic kernel, without networks.
    rms = np.sqrt(np.mean(q[:60] ** 2, axis=0))

    def spatial(a, adj):
        return smooth(a * rms, width, 1.0) if adj else smooth(a, width, 1.0) * rms

    operators = {
        "Gaussian": lambda a, adj: smooth(a, width, base),
        "Empirical": spatial,
        "Kernel": lambda a, adj: neural(a, np.full(SHAPE, base), k, adj),
        "Envelope": lambda a, adj: neural(a, sd, k, adj),
        "Shifted": lambda a, adj: neural(a, np.roll(sd, (21, 36), (0, 1)), k, adj),
    }
    op = basis()
    rows = []
    for j, lev in enumerate(LEVELS):
        G, Y = calibrated(op, fields[:, j], q, idx)
        row = dict(level=float(lev), methods={})
        for name, operator in operators.items():
            p, m = predict(G, Y[60:], operator)
            result = {}
            for tag, a in [
                ("previous", slice(0, 20)),
                ("additional", slice(20, 40)),
                ("fresh", slice(40, 60)),
                ("all", slice(0, 60)),
            ]:
                result[tag] = metrics(p[a], m[a], q[60:][a], idx[60:][a])
            row["methods"][name] = result
            print(
                lev,
                name,
                [
                    [round(np.mean(s[t]), 5) for t in ("mae", "bits", "relative")]
                    for s in result.values()
                ],
                flush=True,
            )
        rows.append(row)
    data = dict(sd=sd.tolist(), kernel=k.tolist(), curve=curve, rows=rows)
    (OUT / "neural_scattering.json").write_text(json.dumps(data, allow_nan=False))
    plot(data)


def plot(data):
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    im = ax[0].imshow(
        data["sd"], extent=(-3.6, 3.6, 8.6, 4.4), cmap="viridis", aspect="auto"
    )
    fig.colorbar(im, ax=ax[0], shrink=0.75)
    ax[0].set(
        title="Learned reflectivity scale", xlabel="Lateral (mm)", ylabel="Depth (mm)"
    )
    for a, key, title in zip(
        ax[1:], ("mae", "relative"), ("Speed MAE (m/s)", "Relative map error")
    ):
        for i, (tag, color) in enumerate(
            zip(
                data["rows"][0]["methods"],
                ["#8b99ae", "#4b65a3", "#a286b9", "#00796b", "#b97840"],
            )
        ):
            v = [np.mean(r["methods"][tag]["all"][key]) for r in data["rows"]]
            a.bar(np.arange(2) + 0.17 * (i - 2), v, 0.16, label=tag, color=color)
        a.set(title=title, xticks=[0, 1], xticklabels=["2%", "15%"], xlabel="Contrast")
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(OUT / "neural_scattering.png", dpi=165)


if __name__ == "__main__":
    run()
