"""CPU autofocus baselines and IQ-only inputs to the learned estimators."""

from functools import lru_cache
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch.nn.functional import interpolate
from .data import ROWS, TX
from .focus import E, X, Z, FS, FC, load

SPEEDS = np.arange(1300.0, 1741.0, 10.0)
APERTURES = {"wide": 0.4, "narrow": 0.2}


def rx_sweep(iq, t0, width):
    # Per-pixel receive coherence for one nearby transmit. Keep the same
    # receiver pitch in both conditions. No interpolation of the speed labels.
    x, z = np.meshgrid(X, Z[4:31])
    x, z = x.ravel(), z.ravel()
    tx = np.argmin(abs(x[:, None] - E[TX[4::10]]), axis=1) * 10 + 4
    mid = np.rint((x - E[0]) / (E[1] - E[0])).astype(int)
    rx = mid[:, None] + np.arange(-76, 77, 2)
    ok = (rx >= 0) & (rx < len(E))
    rx = rx.clip(0, 179)
    ok &= abs(E[rx] - x[:, None]) <= width * z[:, None]
    row, idx = np.where(ok)
    el = rx[row, idx]
    dt = np.hypot(E[TX[tx[row]]] - x[row], z[row]) + np.hypot(E[el] - x[row], z[row])
    n = ok.sum(1)
    out = []
    for c in SPEEDS:
        tau = dt * (1000 / c)
        k = (tau - t0) * FS
        j = k.astype(int)
        assert j.min() >= 0 and j.max() < 1023
        a = iq[tx[row], j, el]
        b = iq[tx[row], j + 1, el]
        y = (a + (k - j) * (b - a)) * np.exp(2j * np.pi * FC * tau)
        re = np.bincount(row, y.real)
        im = np.bincount(row, y.imag)
        cf = (re**2 + im**2) / (n * np.bincount(row, abs(y) ** 2) + 1.0e-15)
        out.append(cf.reshape(27, 32))
    cf = np.asarray(out)
    # Smooth only along candidate speed, then interpolate around the maximum.
    score = gaussian_filter1d(cf.mean((1, 2)), 1.0)
    i = score.argmax()
    bulk = SPEEDS[i]
    if 0 < i < len(score) - 1:
        u, v, w = score[i - 1 : i + 2]
        bulk += 5 * (u - w) / (u + w - 2 * v)
    return bulk, np.pad(cf, ((0, 0), (4, 1), (0, 0)), mode="edge").astype("f")


def path_matrix(x, z, elements, n=8):
    # Bilinear interpolation along straight rays. Integrated distance in mm.
    dist = np.hypot(x[:, None] - elements, z[:, None])
    out = np.zeros((dist.size, n * n), "f")
    row = np.arange(dist.size)
    for alpha in (np.arange(16) + 0.5) / 16:
        ix = ((alpha * x[:, None] + (1 - alpha) * elements - X[0]) * (n - 1) / np.ptp(X)).ravel()
        iz = np.broadcast_to((alpha * z[:, None] - Z[0]) * (n - 1) / np.ptp(Z), dist.shape).ravel()
        i, j = ix.astype(int).clip(0, n - 2), iz.astype(int).clip(0, n - 2)
        a, b = ix - i, iz - j
        for delta, w in [(0, (1 - a) * (1 - b)), (1, a * (1 - b)), (n, (1 - a) * b), (n + 1, a * b)]:
            out[row, j * n + i + delta] += w
    return torch.from_numpy(out * (dist.ravel()[:, None] / 16).astype("f"))


@lru_cache(maxsize=2)
def pairs(width):
    # Adjacent groups of 5 tx and 5 rx. A positive shift on transmit is
    # paired with the opposite shift on receive to preserve the midpoint.
    rng = np.random.default_rng(42)
    x = rng.uniform(-16.5, 16.5, 1152)
    z = rng.uniform(6.0, 39.0, len(x))
    center = x + rng.uniform(-1, 1, len(x)) * (width * z - 1.05)
    r = np.rint((center - E[0]) / 0.201 - 4.5).astype(int).clip(0, 170)
    tx = 10 * np.argmin(abs(E[TX[4::10]] - x[:, None]), axis=1)
    ix = tx[:, None] + np.arange(10)
    ir = r[:, None] + np.arange(10)
    rays = path_matrix(x, z, np.column_stack([E[TX[ix]], E[ir]]))
    return (
        x,
        z,
        center,
        rays,
        torch.from_numpy(ix.reshape(-1, 2, 5, 1)),
        torch.from_numpy(ir.reshape(-1, 2, 1, 5)[:, ::-1].copy()),
    )


def sweep(iq, t0, width):
    x, z, centers, rays, it, ir = pairs(width)
    dist = rays.sum(1).reshape(-1, 2, 2, 5)
    length = dist[:, 0, :, :, None] + dist[:, 1].flip(1)[:, :, None, :]
    sig = torch.from_numpy(iq)

    def evaluate(c):
        tau = length * (1000 / c)
        k = (tau - t0) * FS
        j = k.long()
        assert j.min() >= 0 and j.max() < 1023
        y = sig[it, j, ir] * (1 - (k - j)) + sig[it, j + 1, ir] * (k - j)
        resp = (y * torch.exp((2j * np.pi * FC) * tau)).mean((2, 3))
        a, b = resp.unbind(1)
        return (a * b.conj()).numpy()

    def objective(c):
        p = evaluate(c)
        return 1 - p.real.sum() / (np.abs(p).sum() + 1.0e-12)

    curve = np.array([objective(c) for c in SPEEDS])
    score = gaussian_filter1d(curve, 1.0)
    i = score.argmin()
    bulk = SPEEDS[i]
    if 0 < i < len(score) - 1:
        u, v, w = score[i - 1 : i + 2]
        bulk += 5 * (u - w) / (u + w - 2 * v)
    # Shift each pair to the closest map node and average local features.
    flat = np.argmin(abs(z[:, None] - Z), axis=1) * 32 + np.argmin(abs(x[:, None] - X), axis=1)
    count = np.bincount(flat, minlength=1024)

    def grid(v):
        return (np.bincount(flat, v, minlength=1024) / count.clip(1)).reshape(32, 32)

    features = [(count > 0).reshape(32, 32)]
    for dc in (-60, -30, 0, 30, 60):
        p = evaluate(bulk + dc)
        u = p / (abs(p) + 1.0e-10)
        features.extend(
            [grid(1 - u.real), grid(u.imag * np.sign(E[TX[it[:, 0, 4, 0].numpy()]] - centers))]
        )
        if dc == 0:
            features.append(grid(np.log(abs(p) + 1.0e-10) / 5))
    return bulk, np.asarray(features, dtype="f"), curve


def refine(iq, t0, bulk, width, steps=24):
    _, _, _, rays, it, ir = pairs(width)
    sig = torch.from_numpy(iq)
    delta = torch.zeros(8, 8, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.08)
    for i in range(steps + 1):
        speed = bulk + 20 * delta
        dt = (rays @ (1000 / speed.flatten())).reshape(-1, 2, 2, 5)
        tau = dt[:, 0, :, :, None] + dt[:, 1].flip(1)[:, :, None, :]
        k = (tau - t0) * FS
        j = k.detach().long().clamp(0, 1022)
        y = sig[it, j, ir] * (1 - (k - j)) + sig[it, j + 1, ir] * (k - j)
        responses = (y * torch.exp((2j * np.pi * FC) * tau)).mean((2, 3))
        a, b = responses.unbind(1)
        product = a * b.conj()
        # Magnitude-weighted circular discrepancy with detached reliability.
        weights = product.detach().abs()
        loss = ((1 - product.real / (product.abs() + 1.0e-12)) * weights).sum() / weights.sum()
        if not i:
            start = loss.item()
        if i == steps:
            break
        penalty = delta.diff(dim=0).square().mean() + delta.diff(dim=1).square().mean()
        opt.zero_grad()
        (loss + 0.012 * penalty + 0.003 * delta.square().mean()).backward()
        opt.step()
    result = interpolate(speed.detach()[None, None], size=32, mode="bilinear", align_corners=True)
    return result.numpy()[0, 0], start, loss.item()


def extract(folder, key, mode):
    path = folder / f"phase-{mode}-{key}.npz"
    if path.exists():
        return
    start = time.time()
    iq, c, t0 = load(folder, key)
    width = APERTURES[mode]
    bulk, cf, curve = sweep(iq, t0, width)
    rx = rx_sweep(iq, t0, width)[0] if ROWS[key]["split"] == "pilot" else 0.0
    field, before, after = refine(iq, t0, bulk, width)
    np.savez(
        path, rx=rx, curve=curve, target=c, bulk=bulk, cf=cf, field=field, before=before, after=after
    )
    print(
        key,
        mode,
        round(time.time() - start, 2),
        round(bulk, 2),
        round(before, 3),
        round(after, 3),
        flush=True,
    )


def main(folder, mode, which):
    torch.set_num_threads(1)
    for key, r in ROWS.items():
        if which == "main" and r["split"] == "pilot":
            continue
        if which != "main" and r["split"] != which:
            continue
        if not (folder / f"{key}.ok").exists():
            raise FileNotFoundError(key)
        extract(folder, key, mode)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
