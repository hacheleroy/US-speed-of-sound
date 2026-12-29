"""Cross-phantom conditional sampling of masked RF and differential phase tests."""

import json
import numpy as np
from scipy.special import gammaln
import matplotlib.pyplot as plt
from channel_response import HIDDEN, PHANTOMS, OUT, BANDS, normalize

FREQ = 5 * BANDS
GRID = np.arange(1380, 1701, 10)
DEPTH = np.tile([10.0, 15.0, 20.0, 25.0], 6)


def tiles(key):
    from native_data import Cache, h5py

    with h5py.File(Cache(key)) as f:
        t = f["tracks/track_2"]
        s = t["scan"]
        tx = s["transmit_origins"][:, 0]
        rx = f["probe/probe_geometry"][:, 0]
        fs = float(s["sampling_frequency"][()])
        init = s["initial_times"][:]
        assert np.allclose(tx, rx) and np.allclose(np.diff(rx), 0.0002, atol=1.0e-7)
        raw = t["data/raw_data"][0, :, :, :, 0]
    out = {}
    for stride in [1, 3, 5]:
        rows = []
        for mid in [56, 72, 88, 104, 120, 136]:
            ir = mid + np.rint((np.arange(8) - 3.5) * stride - 0.5).astype(int)
            it = ir[::2]
            assert not np.isin(ir[HIDDEN.any(0)], it).any()
            for depth in DEPTH[:4]:
                u = (
                    np.arange(raw.shape[1])[None, :] * 1.0e6 / fs
                    + init[it, None] * 1.0e6
                    - 2 * depth / 1.54
                )
                win = np.where(abs(u) < 2, 0.5 + 0.5 * np.cos(np.pi * u / 2), 0)
                wave = win[..., None] * np.exp(-2j * np.pi * u[..., None] * FREQ)
                rows.append(np.einsum("itj,itf->ijf", raw[it][:, :, ir], wave))
        out[stride] = normalize(np.stack(rows))
    return out


def design(x):
    return x[:, ~HIDDEN].transpose(2, 0, 1), x[:, HIDDEN].transpose(2, 0, 1)


def regression(x):
    a, b = design(x)
    h = a.conj().transpose(0, 2, 1)
    g = h @ a
    lam = 0.1 * g.trace(axis1=1, axis2=2).real / g.shape[-1]
    return np.linalg.solve(g + lam[:, None, None] * np.eye(g.shape[-1]), h @ b)


def vector(x):
    return x.transpose(1, 0, 2).reshape(x.shape[1], -1)


class Field:
    def __init__(self, a, b, shrink=0.5):
        self.coef = regression(np.concatenate([a, b]))
        e = np.concatenate(
            [
                vector(design(v)[1] - design(v)[0] @ regression(u))
                for u, v in [(a, b), (b, a)]
            ]
        )
        c = e.conj().T @ e / len(e)
        self.C = (
            (1 - shrink) * c
            + shrink * np.diag(c.diagonal().real)
            + np.eye(len(c)) * 1e-8
        )
        self.L = np.linalg.cholesky(self.C)
        self.inv = np.linalg.inv(self.C)
        self.shape = 4.0
        self.p = len(c)
        self.normalizer = (
            gammaln(self.shape)
            - gammaln(self.shape + self.p)
            + self.p * np.log(np.pi * (self.shape - 1))
            + 2 * np.log(self.L.diagonal().real).sum()
        )

    def mean(self, x):
        return vector(design(x)[0] @ self.coef)

    def sample(self, x, n, seed):
        rng = np.random.default_rng(seed)
        size = (n, len(x), self.p)
        u = (rng.normal(size=size) + 1j * rng.normal(size=size)) / np.sqrt(2)
        scale = np.sqrt((self.shape - 1) / rng.gamma(self.shape, size=(*size[:2], 1)))
        return self.mean(x) + scale * (u @ self.L.conj().T)

    def nll(self, e):
        q = ((e @ self.inv) * e.conj()).sum(-1).real
        return (
            self.normalizer + (self.shape + self.p) * np.log1p(q / (self.shape - 1))
        ) / self.p

    def audit(self, x):
        y = vector(design(x)[1])
        e = y - self.mean(x)
        norm = lambda a: np.sqrt((abs(a) ** 2).mean(-1))
        r = self.sample(x, 64, 660)
        energy = norm(r - y).mean(0) - 0.5 * norm(r[:32] - r[32:]).mean(0)
        threshold = (
            (self.shape - 1) * (0.2 ** (-1 / self.shape) - 1) * self.C.diagonal().real
        )
        return dict(
            nmse=((norm(e) / norm(y)) ** 2).tolist(),
            nll=self.nll(e).tolist(),
            coverage=(abs(e) ** 2 <= threshold).mean(1).tolist(),
            energy=energy.tolist(),
        )


def phase(stride, c):
    # Differential two-leg path to the tile center in mm. Remove common time.
    rx = (np.arange(8) - 3.5) * 0.2 * stride
    depth = DEPTH[:, None]
    excess = np.hypot(rx, depth) - depth
    length = excess[:, ::2, None] + excess[:, None, :]
    return np.exp(-2j * np.pi * FREQ * length[..., None] * (1000 / c - 1000 / 1540))


def profile(net, x, stride, injected):
    # Rotate observations and targets together. Test only a relative phase law.
    z = x * phase(stride, injected)
    trials = np.concatenate([z * phase(stride, c).conj() for c in GRID])
    e = vector(design(trials)[1]) - net.mean(trials)
    return net.nll(e).reshape(len(GRID), len(x))


def run():
    bank = {key: tiles(key) for key in PHANTOMS}
    rows = []
    for stride in [1, 3, 5]:
        for key in PHANTOMS:
            x = bank[key][stride]
            a, b = [v[stride] for k, v in bank.items() if k != key]
            model = Field(a, b)
            row = dict(
                key=key,
                stride=stride,
                full=model.audit(x),
                diagonal=Field(a, b, 1.0).audit(x),
            )
            curves = {c: profile(model, x, stride, c) for c in [1460, 1540, 1620]}
            row["profiles"] = {c: u.tolist() for c, u in curves.items()}
            row["optima"] = [int(GRID[u.mean(1).argmin()]) for u in curves.values()]
            row["penalty"] = [
                float((curves[c][16] - curves[1540][16]).mean()) for c in (1460, 1620)
            ]
            rows.append(row)
            print(
                key,
                stride,
                {k: round(float(np.mean(v)), 5) for k, v in row["full"].items()},
                row["optima"],
                row["penalty"],
                flush=True,
            )
    (OUT / "masked_field.json").write_text(
        json.dumps(dict(grid=GRID.tolist(), rows=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, key in enumerate(PHANTOMS):
        part = [r for r in rows if r["key"] == key]
        for a, k in zip(ax[:2], ["nmse", "coverage"]):
            a.bar(
                np.arange(3) + 0.26 * (j - 1),
                [np.mean(r["full"][k]) for r in part],
                0.26,
                label=key,
                color=["#7188a6", "#b67239", "#007964"][j],
            )
        ax[2].plot(
            [1.4, 4.2, 7.0],
            [np.mean(r["penalty"]) for r in part],
            marker="o",
            color=["#7188a6", "#b67239", "#007964"][j],
        )
    for a, title in zip(
        ax, ["Masked RF NMSE", "80% disk coverage", "NLL change (nats / entry)"]
    ):
        a.set(title=title, xlabel="Receive span (mm)")
        a.spines[["top", "right"]].set_visible(False)
    for a, value in zip(ax, [1, 0.8, 0]):
        a.axhline(value, color=".3", ls="--")
    for a in ax[:2]:
        a.set(xticks=range(3), xticklabels=["1.4", "4.2", "7.0"])
    ax[2].set_xticks([1.4, 4.2, 7.0])
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "masked_field.png", dpi=150)


if __name__ == "__main__":
    run()
