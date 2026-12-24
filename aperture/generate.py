"""P3. Conditional contrasts and bulk residuals under explicit transmit masks."""

from pathlib import Path
import math, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from nvraw.flow import Velocity, spectral, power, crps
from nvraw.focus import E, FS, FC
from nvraw.metrics import describe
from .study import data, representation, save, Correction, BUDGET
from .data import ids, complete, load, ROWS

# Three pairs spanning the aperture, shared by every design at P3 and P4.
ANCHOR = np.array([27, 32, 87, 92, 147, 152])
FREE = np.setdiff1d(np.arange(180), ANCHOR)


def estimate(iq, t0):
    # The input contains exactly the six anchor traces (all receivers).
    assert iq.shape == (6, 1024, 180)
    rng = np.random.default_rng(42)
    x = rng.uniform(-16.5, 16.5, 1152)
    z = rng.uniform(6.0, 39.0, len(x))
    idx = np.argmin(abs(x[:, None] - E[ANCHOR].reshape(3, 2).mean(1)), 1)
    it = idx[:, None] * 2 + np.arange(2)
    mid = x + rng.uniform(-1, 1, len(x)) * (0.4 * z - 1.05)
    start = np.rint((mid - E[0]) / 0.201 - 4.5).astype(int).clip(0, 170)
    ir = (start[:, None] + np.arange(10)).reshape(-1, 2, 5)[:, ::-1]
    length = np.hypot(E[ANCHOR[it]] - x[:, None], z[:, None])[..., None] + np.hypot(
        E[ir] - x[:, None, None], z[:, None, None]
    )
    speeds = np.arange(1300, 1741, 10)
    curve = []
    for c in speeds:
        tau = length * 1000 / c
        a = (tau - t0) * FS
        j = a.astype(int)
        assert j.min() >= 0 and j.max() < 1023
        u = iq[it[..., None], j, ir]
        v = iq[it[..., None], j + 1, ir]
        h = ((u + (a - j) * (v - u)) * np.exp(2j * np.pi * FC * tau)).mean(-1)
        p = h[:, 0] * h[:, 1].conj()
        curve.append(1 - p.real.sum() / (np.abs(p).sum() + 1e-12))
    return speeds[gaussian_filter1d(curve, 1).argmin()]


def mask(n, rng=None):
    if n == 6:
        return ANCHOR.copy()
    extra = (
        rng.choice(FREE, n - 6, replace=False)
        if rng is not None
        else FREE[np.floor((np.arange(n - 6) + 0.5) * len(FREE) / (n - 6)).astype(int)]
    )
    return np.sort(np.r_[ANCHOR, extra])


def features(r, tx, bulk):
    assert np.isin(ANCHOR, tx).all() and len(np.unique(tx)) == len(tx)
    f = representation(r, tx=tx)
    # Local mask density plus global aperture descriptors, independent of hidden firings.
    density = np.exp(-0.5 * ((np.linspace(0, 179, 32)[:, None] - tx) / 9) ** 2).mean(1)
    g = np.broadcast_arrays(
        (bulk[:, None, None] - 1480) / 80,
        density[None, None, :] * 5,
        np.full((1, 32, 1), len(tx) / 180),
        np.full((1, 1, 1), tx.std() / 52),
    )
    return torch.cat([f, torch.tensor(np.stack(g, 1), dtype=torch.float32)], 1)


def pack(folder, split):
    r, y = data(folder, split)
    bulk = np.array([np.load(folder / f"bulk-{k}.npy").item() for k in ids(split)])
    return r, y, bulk


def fit(folder):
    r, y, b = pack(folder, "train")
    rng = np.random.default_rng(2027)
    bank = [
        features(r, mask(n, s), b) for s in [None, rng, rng, rng, rng] for n in BUDGET
    ]
    x = torch.stack(bank)
    y = torch.tensor((y - b[:, None, None]) / 20, dtype=torch.float32)[:, None]
    scale = power(y)
    z = spectral(y, 1 / scale)
    models = {}
    for method in ("cnn", "flow", "diffusion"):
        torch.manual_seed(301)
        net = (Correction if method == "cnn" else Velocity)(24)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for epoch in range(60):
            if epoch == 45:
                opt.param_groups[0]["lr"] = 0.0006
            for idx in torch.randperm(len(y)).split(8):
                u = x[torch.randint(len(x), (len(idx),)), idx]
                if method == "cnn":
                    loss = (net(u) - y[idx]).square().mean()
                else:
                    noise = torch.randn_like(z[idx])
                    t = torch.rand(len(idx), 1, 1, 1) * math.pi / 2
                    state = t.cos() * noise + t.sin() * z[idx]
                    target = (
                        t.cos() * z[idx] - t.sin() * noise
                        if method == "flow"
                        else noise
                    )
                    loss = (net(state, t, net.cond(u)) - target).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        print(method, float(loss.detach()))
        models[method] = net.eval()
    torch.save(
        ({m: v.state_dict() for m, v in models.items()}, scale),
        folder / "generators.pt",
    )
    return models, scale


@torch.no_grad()
def draw(net, method, x, b, scale, seed=577, draws=32, steps=16):
    if method == "cnn":
        return net(x).numpy() * 20 + b[:, None, None, None]
    rng = torch.Generator().manual_seed(seed)
    out = []
    for c in net.cond(x):
        v = torch.randn(draws, 1, 32, 32, generator=rng)
        dt = (math.pi / 2) / steps
        for i in range(steps):
            # Cosine VP noise schedule with t increasing from noise to data.
            t = torch.tensor(i * dt if method == "flow" else (i + 0.5) * dt)
            h = net(v, t, c[None].expand(draws, -1, -1, -1))
            if method == "flow":
                v = math.cos(dt) * v + math.sin(dt) * h
            else:
                # Deterministic DDIM from the mid-step noise level. Bound the whitened estimate.
                clean = ((v - t.cos() * h) / t.sin()).clamp(-4, 4)
                nt = min(math.pi / 2, (i + 1.5) * dt)
                v = math.sin(nt) * clean + math.cos(nt) * h
        out.append(spectral(v, scale)[:, 0].numpy())
    return b[:, None, None, None] + 20 * np.stack(out)


def calibrate(y, s):
    return float(np.quantile(abs(y - s.mean(1)) / s.std(1).clip(0.01), 0.90))


def score(y, s, q=None):
    m = s.mean(1)
    a = describe(y, m)
    if s.shape[1] > 1:
        w = s.std(1).clip(0.01) * q
        ok = (abs(y - m) <= w).mean((1, 2))
        a.update(
            crps=crps(y, s),
            scale90=q,
            coverage90=float(ok.mean()),
            worst=float(ok.min()),
            width=float(2 * w.mean()),
            per_case_coverage=ok.tolist(),
            spread=float(s.std(1).mean()),
        )
    return a


def run(folder):
    torch.set_num_threads(2)
    complete()
    for k in ROWS:
        path = folder / f"bulk-{k}.npy"
        if path.exists():
            continue
        # Only read the six permitted firings.
        import h5py, hdf5plugin

        with h5py.File(folder / f"{k}.h5") as f:
            tr = f["tracks/track_0"]
            a = (
                np.stack([tr["data/raw_data"][0, int(i)] for i in ANCHOR])
                .view("complex64")
                .squeeze(-1)
            )
            t0 = float(tr["scan/initial_times"][()].ravel()[0] * 1.0e6)
        np.save(path, estimate(a, t0))
    models, scale = fit(folder)
    r, y, b = pack(folder, "test")
    rc, yc, bc = pack(folder, "cal")
    results = {"bulk": describe(y, b[:, None, None]), "budgets": {}}
    for n in BUDGET:
        tx = mask(n)
        u = features(r, tx, b)
        uc = features(rc, tx, bc)
        row = {}
        for m, net in models.items():
            q = (
                None
                if m == "cnn"
                else calibrate(yc, draw(net, m, uc, bc, scale, seed=576))
            )
            s = draw(net, m, u, b, scale)
            row[m] = score(y, s, q)
            if n in [6, 12, 180]:
                np.save(folder / f"{m}-{n}.npy", s)
            print(n, m, row[m]["rmse"], row[m].get("coverage90"))
        results["budgets"][str(n)] = row
    save("generative", results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
