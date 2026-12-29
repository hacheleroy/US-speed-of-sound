"""Supervised joint posterior from complete, background-subtracted simulated RF."""

import json, tempfile
import numpy as np
from pathlib import Path
from wave_prior import C, H, ROI, PEAK, LEVELS, OUT, compile_solver, maps, lens, TX, RX


def broadband(solver, i):
    x, z, q = maps(H, 5500 + i)
    nz, nx = x.shape
    dt = H / 5
    t = np.arange(1000) * dt
    r = (np.pi * (t - 1.6)) ** 2
    pulse = (1 - 2 * r) * np.exp(-r)
    cb = (C[i % 5] + PEAK * lens(x, z)) / 1000
    k = (cb * dt / H) ** 2
    edge = np.minimum(10 - abs(x), 10 - abs(z - 4))
    sponge = dt * 7 * np.maximum(1 - edge / 2.5, 0) ** 3
    sensor = lambda d: np.rint((10 + d) / H + nx * round(6 / H)).astype(np.int32)
    y = np.empty((len(TX), 4, len(RX), len(t)), dtype=np.float32)
    solver(
        nx,
        nz,
        len(t),
        len(TX),
        len(RX),
        sensor(TX),
        sensor(RX),
        *[
            np.ascontiguousarray(v, dtype=np.float32)
            for v in [pulse, k, q, sponge, LEVELS]
        ],
        y,
    )
    return (
        np.fft.rfft(y[:, 2:].astype(float) - y[:, 0:1], axis=-1)
        .transpose(1, 0, 2, 3)
        .astype(np.complex64)
    )


def generate(folder, n=100):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        f = compile_solver(d)
        for i in range(n):
            p = folder / f"rf_{i}.npy"
            if not p.exists():
                np.save(p, broadband(f, i))
            if i % 5 == 4:
                print(i + 1, flush=True)
    return np.stack([np.load(folder / f"rf_{i}.npy") for i in range(n)])


import torch
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt


def delays():
    # The simulator uses a known lens. Focus every complex trace at every speed.
    x, z, _ = maps(H, 5500)
    x, z = x[ROI][::2, ::2].ravel(), z[ROI][::2, ::2].ravel()

    def leg(a):
        u = (np.arange(32) + 0.5) / 32
        a = a[:, None]
        d = PEAK * lens(a[..., None] + (x - a)[..., None] * u, z[:, None] * u)
        return np.hypot(x - a, z) * (1000 / (C[:, None, None, None] + d)).mean(-1)

    return ((leg(TX)[:, :, None] + leg(RX)[:, None, :] + 1.6) / 0.02).reshape(
        5, 32, 22 * 37
    )


def focus(data, three=False):
    # Complex analytic time signal, then interpolation per channel. No channel sum
    # until after building the full 32-view input to a shared spatial network.
    delay = delays()
    start = delay.astype(int)
    assert start.max() < 999 and start.min() >= 0
    f = delay - start
    out = []
    for y in data.reshape(-1, 32, 501):
        a = np.zeros((32, 1000), np.complex64)
        a[:, :501] = y
        a[:, 1:500] *= 2
        if three:
            a[:, np.setdiff1d(np.arange(501), [15, 20, 25])] = 0
        x = np.fft.ifft(a, axis=-1)
        b = np.arange(32)[:, None]
        field = (1 - f) * x[b, start] + f * x[b, start + 1]
        field /= np.sqrt(np.mean(abs(field) ** 2) + 1.0e-30)
        stack = np.concatenate([field.real, field.imag], 1).astype("float32")
        out.append(stack.reshape(5, 64, 22, 37))
    return torch.from_numpy(np.stack(out))


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(68, 12, 1), nn.SiLU(), nn.Conv2d(12, 12, 3, padding=1), nn.SiLU()
        )
        self.map = nn.Conv2d(12, 2, 3, padding=1)
        self.speed = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        n, k = x.shape[:2]
        x = x.flatten(0, 1)
        views = x.reshape(len(x), 2, 32, 22, 37)
        avg = views.mean(2)
        h = self.stem(
            torch.cat(
                [
                    x,
                    avg,
                    avg.square().sum(1, keepdim=True),
                    x.square().mean(1, keepdim=True),
                ],
                1,
            )
        )
        z = torch.cat([h.mean((2, 3)), h.square().mean((2, 3))], 1)
        logits = self.speed(z).reshape(n, k)
        mu, raw = (
            F.interpolate(
                self.map(h), size=(43, 73), mode="bilinear", align_corners=True
            )
            .reshape(n, k, 2, 43, 73)
            .unbind(2)
        )
        return logits, 0.16 * mu, 0.012 + 0.16 * F.softplus(raw)


def loss(logits, mu, sd, label, q):
    b = torch.arange(len(label))
    # Composite supervised objective, averaging the map NLL over pixels.
    s = sd[b, label]
    nll = s.log() + 0.5 * ((mu[b, label] - q) / s).square()
    return F.cross_entropy(logits, label) + nll.mean()


def fit(x, q, labels, train, valid, seed):
    torch.manual_seed(seed)
    net = Joint().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    curve = []
    best = float("inf")
    for epoch in range(24):
        for ids in train[torch.randperm(len(train))].split(10):
            obj = loss(*net(x[ids]), labels[ids], q[ids])
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        with torch.no_grad():
            val = loss(*net(x[valid]), labels[valid], q[valid]).item()
            curve.append(val)
            if val < best:
                best = val
                weights = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.eval(), curve


def summarize(w, mu, sd, target, y):
    # Mixture over ensemble members and candidate speeds.
    Q = (w[..., None, None] * mu).sum((0, 2))
    p = w.sum(0)
    pred = p @ torch.Tensor(C)

    def quantile(prob):
        lo = (mu - 9 * sd).amin((0, 2))
        hi = (mu + 9 * sd).amax((0, 2))
        for _ in range(14):
            z = (lo + hi) / 2
            cdf = (
                w[..., None, None] * torch.special.ndtr((z[None, :, None] - mu) / sd)
            ).sum((0, 2))
            lo, hi = torch.where(cdf < prob, z, lo), torch.where(cdf < prob, hi, z)
        return (lo + hi) / 2

    low, high = quantile(0.1), quantile(0.9)
    covered = (target >= low) & (target <= high)
    important = target.abs() > 0.2
    norm = lambda z: z.flatten(1).norm(dim=1)
    return (
        dict(
            prob=p.tolist(),
            mae=abs(pred - torch.Tensor(C)[y]).tolist(),
            bits=(5 * p[torch.arange(len(y)), y]).clamp_min(1.0e-30).log2().tolist(),
            relative=(norm(Q - target) / norm(target)).tolist(),
            coverage=covered.float().mean((1, 2)).tolist(),
            active=((covered & important).sum((1, 2)) / important.sum((1, 2))).tolist(),
        ),
        Q,
    )


def run(folder):
    torch.set_num_threads(1)
    raw = generate(folder)
    idx = torch.arange(100).repeat_interleave(2)
    labels = idx % 5
    train = torch.where(idx < 60)[0]
    valid = torch.where(idx >= 80)[0]
    test = torch.where((idx >= 60) & (idx < 80))[0]
    q = torch.Tensor(np.stack([maps(H, 5500 + i)[2][ROI] for i in range(100)]))[idx]
    out = {}
    examples = [q[test[0]].numpy()]
    for tag in ["Three bands", "Full RF"]:
        x = focus(raw, tag == "Three bands")
        print(tag, x.shape, flush=True)
        predictions = []
        curves = []
        for seed in [570, 571, 572]:
            net, curve = fit(x, q, labels, train, valid, seed)
            with torch.no_grad():
                predictions.append(net(x[test]))
            curves.append(curve)
            print(seed, min(curve), flush=True)
        logits, mu, sd = [torch.stack(t) for t in zip(*predictions)]
        w = logits.softmax(-1) / len(curves)
        rows = []
        for j in range(2):
            sel = slice(j, None, 2)
            r, Q = summarize(
                w[:, sel], mu[:, sel], sd[:, sel], q[test[sel]], labels[test[sel]]
            )
            rows.append(r)
            if j == 0:
                examples.append(Q[0].numpy())
            print(
                tag,
                j,
                *[
                    np.mean(r[k])
                    for k in ["mae", "bits", "relative", "coverage", "active"]
                ],
                flush=True,
            )
        out[tag] = dict(curves=curves, rows=rows)
        del x
    (OUT / "rf_posterior.json").write_text(json.dumps(out, allow_nan=False))
    plot(out, examples)


def plot(out, examples):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for a, z, title in zip(
        ax[0],
        examples,
        ["Signed contrast (truth)", "Three-band mean", "Full-spectrum mean"],
    ):
        a.imshow(z, cmap="RdBu_r", vmin=-1, vmax=1, extent=(-3.6, 3.6, 8.6, 4.4))
        a.set(title=title, xlabel="Lateral (mm)", ylabel="Depth (mm)")
    for a, key, title in zip(
        ax[1],
        ["mae", "relative", "active"],
        ["Speed MAE (m/s)", "Relative map error", "80% coverage at |q| > 0.2"],
    ):
        for j, (tag, color) in enumerate(zip(out, ["#47659b", "#007a68"])):
            vals = [np.mean(r[key]) for r in out[tag]["rows"]]
            a.bar(np.arange(2) + 0.36 * (j - 0.5), vals, 0.35, color=color, label=tag)
        if key == "active":
            a.axhline(0.8, color=".3", ls="--", lw=1)
        a.set(
            xticks=range(2), xticklabels=["2%", "15%"], xlabel="Contrast", title=title
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(OUT / "rf_posterior.png", dpi=165)


if __name__ == "__main__":
    run("rf_cache")
