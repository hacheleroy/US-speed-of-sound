"""Conditional flow matching on spectrally whitened residual speed maps."""

from pathlib import Path
import sys
import math
import numpy as np
from scipy.fft import dct
import torch
from torch import nn
from .point import inputs, target
from .metrics import describe, read, write

DRAWS = 64
STEPS = 16


def cosine(n=32):
    return torch.tensor(dct(np.eye(n), axis=0, norm="ortho"), dtype=torch.float32)


def spectral(x, scale):
    b = cosine(x.shape[-1])
    return b.T @ ((b @ x @ b.T) * scale) @ b


def power(y):
    # Pool coefficients of similar frequency for a stable RMS estimate.
    b = cosine()
    v = (b @ y @ b.T).square().mean((0, 1))
    p = torch.arange(32) ** 2
    band = torch.sqrt(p[:, None] + p[None, :]).long()
    out = torch.empty_like(v)
    for k in torch.unique(band):
        out[band == k] = v[band == k].mean().sqrt()
    return out.clamp_min(0.03)


class Velocity(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.cond = nn.Sequential(nn.Conv2d(n, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 8, 1))
        self.local = nn.Sequential(
            nn.Conv2d(11, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, y, t, c):
        return self.local(torch.cat([y, t.sin().expand_as(y), t.cos().expand_as(y), c], dim=1))


def train(d):
    torch.manual_seed(183)
    x, y = inputs(d), target(d)
    scale = power(y)
    z = spectral(y, 1 / scale)
    model = Velocity(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(60):
        if epoch == 45:
            opt.param_groups[0]["lr"] = 0.0005
        for i in torch.randperm(len(x)).split(10):
            u, v = x[i], z[i]
            if torch.rand(()) < 0.5:
                u, v = u.flip(-1), v.flip(-1)
            noise = torch.randn_like(v)
            t = torch.rand(len(i), 1, 1, 1) * math.pi / 2
            state = t.cos() * noise + t.sin() * v
            truth = t.cos() * v - t.sin() * noise
            loss = (model(state, t, model.cond(u)) - truth).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), scale


@torch.no_grad()
def sample(model, scale, d, seed, draws=DRAWS, steps=STEPS):
    rng = torch.Generator().manual_seed(seed)
    cond = model.cond(inputs(d))
    da = math.pi / (2 * steps)
    out = []
    for c in cond:
        y = torch.randn(draws, 1, 32, 32, generator=rng)
        for k in range(steps):
            v = model(y, torch.tensor(k * da), c[None].expand(draws, -1, -1, -1))
            y = math.cos(da) * y + math.sin(da) * v
        out.append(spectral(y, scale)[:, 0].numpy())
    return d["bulk"][:, None, None, None] + 20 * np.stack(out)


def crps(y, samples):
    # Empirical CRPS, averaged over nodes and maps.
    n = samples.shape[1]
    a = np.sort(samples, axis=1)
    weights = (2 * np.arange(n) + 1 - n)[None, :, None, None]
    return float(abs(samples - y[:, None]).mean() - (a * weights).mean() / n)


def summarize(d, samples):
    y = d["target"]
    row = describe(y, samples.mean(1))
    row["crps"] = crps(y, samples)
    row["draws"] = samples.shape[1]
    row["mean_pixel_sd"] = float(samples.std(1).mean())
    return row


def main(folder):
    torch.set_num_threads(2)
    model, scale = train(read(folder, "wide", "train"))
    torch.save((model.state_dict(), scale), folder / "flow.pt")
    test = read(folder, "wide", "test")
    samples = sample(model, scale, test, 124)
    np.save(folder / "wide_test.npy", samples)
    row = summarize(test, samples)
    row["parameters"] = sum(p.numel() for p in model.parameters())
    write("flow.json", row)
    print(row)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
