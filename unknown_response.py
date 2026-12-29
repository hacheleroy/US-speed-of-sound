"""Empirical speed identifiability with hidden scatterers, response and noise."""

import json, sys
import numpy as np
from scipy.linalg import cho_solve
from scipy.special import softmax
import matplotlib.pyplot as plt
from continuous_speed import fields, generate, TRAIN, TEST, N, BANDS, OUT
from wave_prior import real

CASES = [
    ("Clean", 0, np.inf),
    ("Noise20", 0, 20),
    ("Noise5", 0, 5),
    ("Response", 0.1, np.inf),
    ("Both20", 0.1, 20),
    ("Both5", 0.1, 5),
    ("Shift", 0.35, 5),
]


def measure(u, delay, snr, seed):
    # Unknown residual frequency response after homogeneous subtraction and gating.
    g = np.random.default_rng(seed)
    n = len(u)
    t = np.asarray(delay).reshape(-1, 1, 1, 1)
    strength = np.minimum(abs(t) / 0.1, 1.0)
    gain = g.normal(size=(n, 1, 8, 1)) * 0.12
    tilt = g.normal(size=(n, 1, 1, 1)) * 0.35
    h = np.exp(
        strength * (gain + tilt * (BANDS - 0.85))
        - 2j * np.pi * BANDS * (t + strength * g.normal(size=(n, 1, 8, 1)) * 0.025)
    )
    a = u * h
    noise = (g.normal(size=a.shape) + 1j * g.normal(size=a.shape)) / np.sqrt(2)
    rms = np.sqrt(np.mean(abs(a) ** 2, axis=(1, 2, 3), keepdims=True))
    return real(a + noise * rms * 10.0 ** (-np.asarray(snr).reshape(-1, 1, 1, 1) / 20))


class Expert:
    def __init__(self, x, y):
        self.x = x.mean(0)
        self.y = y.mean(0)
        a = x - self.x
        b = y - self.y
        n, d = a.shape
        # Observation nugget regularizes the empirical covariance.
        self.var = 0.035 * np.mean(a * a)
        self.a = a / np.sqrt(n - 1)
        self.b = b / np.sqrt(n - 1)
        self.L = np.linalg.cholesky(self.a @ self.a.T + self.var * np.eye(n))
        self.logdet = 2 * np.log(self.L.diagonal()).sum() + (d - n) * np.log(self.var)
        self.root = np.sqrt(self.var) * np.linalg.solve(self.L, self.b)

    def infer(self, x):
        r = x - self.x
        z = self.a @ r.T
        w = cho_solve((self.L, True), z)
        q = (np.sum(r * r, axis=1) - (z * w).sum(0)) / self.var
        return self.y + w.T @ self.b, -0.5 * (self.logdet + q)


def train(u, y):
    # Six experts, one per contrast and delay bin. No test map enters the fit.
    g = np.random.default_rng(632)
    bank = []
    for j in range(2):
        for k, t in enumerate([-0.1, 0.0, 0.1]):
            delay = t + g.uniform(-0.05, 0.05, TRAIN)
            snr = g.uniform(5, 30, TRAIN)
            x = measure(u[:TRAIN, j], delay, snr, 630 + j * 3 + k)
            bank.append(x)
    return [Expert(x, y[:TRAIN]) for x in bank], [
        Expert(np.vstack(bank), np.tile(y[:TRAIN], (6, 1)))
    ]


def posterior(nets, x):
    means, ll = zip(*(m.infer(x) for m in nets))
    return np.stack(means, 1), np.stack(ll, 1)


def moments(mu, w, nets):
    m = (mu * w[:, :, None]).sum(1)
    var = w @ np.stack([(e.root**2).sum(0) for e in nets]) + (
        ((mu - m[:, None]) ** 2) * w[:, :, None]
    ).sum(1)
    return m, np.sqrt(var.clip(1e-12))


def draws(nets, mu, w, k, seed):
    g = np.random.default_rng(seed)
    ids = (g.random((k, len(w), 1)) > w.cumsum(1)[None, :, :-1]).sum(2)
    out = mu[np.arange(len(w))[None], ids]
    for j, e in enumerate(nets):
        mask = ids == j
        out[mask] += g.normal(size=(mask.sum(), len(e.root))) @ e.root
    return out


def tune(nets, x, y):
    mu, ll = posterior(nets, x)
    ts = [1, 4, 16, 64, 256, 1024] if len(nets) > 1 else [1]
    losses = []
    for t in ts:
        w = softmax(ll / t, 1)
        m, _ = moments(mu, w, nets)
        losses.append(np.mean((m - y) ** 2))
    t = ts[np.argmin(losses)]
    w = softmax(ll / t, 1)
    m, _ = moments(mu, w, nets)
    sim = draws(nets, mu, w, 64, 636)
    lo, hi = np.quantile(sim, [0.1, 0.9], axis=0)
    scale = np.quantile(
        np.where(y > m, (y - m) / (hi - m).clip(0.01), (m - y) / (m - lo).clip(0.01)),
        0.8,
    )
    return t, float(scale)


def assess(nets, x, y, t, scale):
    mu, ll = posterior(nets, x)
    w = softmax(ll / t, 1)
    m, _ = moments(mu, w, nets)
    sim = draws(nets, mu, w, 64, 637)
    sim = m + scale * (sim - m)
    lo, hi = np.quantile(sim, [0.1, 0.9], axis=0)
    norm = lambda a: np.sqrt((a * a).mean(-1))
    energy = norm(sim - y).mean(0) - 0.5 * norm(sim[:32] - sim[32:]).mean(0)
    return dict(
        rmse=norm(m - y).tolist(),
        energy=energy.tolist(),
        width=(hi - lo).mean(1).tolist(),
        coverage=((y <= hi) & (y >= lo)).mean(1).tolist(),
        peak_mass=w.max(1).tolist(),
    )


def run(raw):
    y = fields().reshape(N, -1)
    u = raw[1:, 1:] - raw[0, 0]
    mix, pool = train(u, y)
    g = np.random.default_rng(639)
    v = measure(
        u[TRAIN:TEST].reshape(-1, 4, 8, len(BANDS)),
        g.uniform(-0.15, 0.15, 64),
        g.uniform(5, 30, 64),
        640,
    )
    models = {"Pooled": pool, "Mixture": mix}
    params = {
        k: tune(net, v, np.repeat(y[TRAIN:TEST], 2, axis=0))
        for k, net in models.items()
    }
    print(params, flush=True)
    truth = np.repeat(y[TEST:], 2, axis=0)
    prior = np.sqrt(np.mean((truth - y[:TRAIN].mean(0)) ** 2, 1))
    rows = {}
    for name, d, snr in CASES:
        x = measure(
            u[TEST:].reshape(-1, 4, 8, len(BANDS)),
            d * np.tile([-1, 1, 1, -1], 32),
            snr,
            642,
        )
        rows[name] = {}
        for tag, net in models.items():
            r = assess(net, x, truth, *params[tag])
            rows[name][tag] = r
            print(
                name,
                tag,
                {
                    k: np.round([np.mean(a[:64]), np.mean(a[64:])], 3)
                    for k, a in r.items()
                },
                flush=True,
            )
    (OUT / "unknown_response.json").write_text(
        json.dumps(
            dict(rows=rows, params=params, prior=prior.tolist()), allow_nan=False
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.2), layout="constrained")
    for a, key, title in zip(
        ax,
        ["rmse", "energy", "coverage"],
        ["Map RMSE (m/s)", "Energy score (m/s)", "80% pixel coverage"],
    ):
        for tag, c in zip(models, ["#4278aa", "#007962"]):
            for j, label in enumerate(["Single", "Double"]):
                values = [
                    np.mean(v[tag][key][j * 64 : (j + 1) * 64]) for v in rows.values()
                ]
                a.plot(
                    range(7),
                    values,
                    ["o-", "s--"][j],
                    color=c,
                    label=tag + " · " + label,
                )
        if key == "coverage":
            a.axhline(0.8, color=".4", ls=":")
        if key == "rmse":
            for j in (0, 1):
                a.axhline(prior[j * 64 : (j + 1) * 64].mean(), color=".6", lw=1, ls=":")
        a.set(title=title, xticks=range(7), xticklabels=rows.keys())
        a.tick_params(axis="x", rotation=50, labelsize=9)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(OUT / "unknown_response.png", dpi=150)


if __name__ == "__main__":
    run(generate(sys.argv[1], True))
