"""Resolve a common instrumental delay by marginalizing its RF phase ramp."""

import sys, json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from unknown_response import Expert, measure, draws, real
from continuous_speed import generate, fields, TRAIN, TEST, N, BANDS, OUT

GRID = np.linspace(-0.5, 0.5, 41)
VIEWS = {
    "Single bin": (slice(None), [7]),
    "One TX": (slice(1, 2), slice(None)),
    "Full": (slice(None), slice(None)),
}


def rotate(x, d):
    return x * np.exp(2j * np.pi * np.asarray(d).reshape(-1, 1, 1, 1) * BANDS)


def unpack(x):
    a, b = np.split(x, 2, axis=1)
    return (a + 1j * b).reshape(-1, 4, 8, len(BANDS))


def view(x, kind):
    tx, b = VIEWS[kind]
    return real(x[:, tx, :, :][..., b])


def infer(net, x, kind, delay_grid=GRID):
    means, scores = zip(*(net.infer(view(rotate(x, d), kind)) for d in delay_grid))
    return np.stack(means, 1), np.stack(scores, 1)


def sample(net, mus, weights, seed):
    m = np.einsum("ni,nij->nj", weights, mus)
    return m, draws([net] * len(weights.T), mus, weights, 64, seed)


def calibrate(net, x, y, kind):
    mu, ll = infer(net, x, kind)

    def loss(t):
        m = np.einsum("ni,nij->nj", softmax(ll / t, 1), mu)
        return np.mean((m - y) ** 2)

    temp = min([1, 4, 16, 64, 256, 1024], key=loss)
    m, s = sample(net, mu, softmax(ll / temp, 1), 6402)
    lo, hi = np.quantile(s, [0.1, 0.9], axis=0)
    scale = np.where(
        y > m, (y - m) / (hi - m).clip(0.01), (m - y) / (m - lo).clip(0.01)
    )
    return temp, float(np.quantile(scale, 0.8))


def score(net, x, y, d, kind, temp, scale):
    mu, ll = infer(net, x, kind)
    w = softmax(ll / temp, 1)
    m, s = sample(net, mu, w, 6403)
    s = m + scale * (s - m)
    lo, hi = np.quantile(s, [0.1, 0.9], axis=0)
    oracle = net.infer(view(rotate(x, d), kind))[0]
    norm = lambda z: np.sqrt((z * z).mean(-1))
    return {
        k: v.tolist()
        for k, v in dict(
            rmse=norm(m - y),
            oracle=norm(oracle - y),
            fixed=norm(mu[:, len(GRID) // 2] - y),
            timing_ns=1000 * abs(w @ GRID - d),
            coverage=((y >= lo) & (y <= hi)).mean(1),
            width=(hi - lo).mean(1),
            energy=norm(s - y).mean(0) - 0.5 * norm(s[:32] - s[32:]).mean(0),
        ).items()
    }


def build(raw):
    g = np.random.default_rng(6400)
    y = fields().reshape(N, -1)
    u = raw[1:, 1:] - raw[0, 0]

    def data(sl, reps, seed):
        a = np.tile(u[sl].reshape(-1, 4, 8, 12), (reps, 1, 1, 1))
        d = g.uniform(-0.45, 0.45, len(a))
        x = unpack(measure(a, d, g.uniform(5, 30, len(a)), seed))
        return x, np.tile(np.repeat(y[sl], 2, 0), (reps, 1)), d

    x, ytr, d = data(slice(0, TRAIN), 3, 6401)
    xv, yv, _ = data(slice(TRAIN, TEST), 1, 6404)
    xt = u[TEST:].reshape(-1, 4, 8, 12)
    truth = np.repeat(y[TEST:], 2, 0)
    cases = {}
    for shift, snr in [(100, 20), (100, 5), (350, 5)]:
        dt = shift * 0.001 * np.tile([-1, 1, 1, -1], 32)
        cases[f"{shift} ns / {snr} dB"] = (unpack(measure(xt, dt, snr, 642)), dt)
    dt = g.uniform(-0.45, 0.45, len(xt))
    cases["Random / 5 dB"] = (unpack(measure(xt, dt, 5, 6405)), dt)
    rows = {}
    for kind in VIEWS:
        net = Expert(view(rotate(x, d), kind), ytr)
        pooled = Expert(view(x, kind), ytr)
        temp, scale = calibrate(net, xv, yv, kind)
        print(kind, temp, scale)
        rows[kind] = dict(temp=temp, scale=scale, cases={})
        for case, (obs, dt) in cases.items():
            r = score(net, obs, truth, dt, kind, temp, scale)
            mean = pooled.infer(view(obs, kind))[0]
            r["pooled"] = np.sqrt(np.mean((mean - truth) ** 2, axis=1)).tolist()
            rows[kind]["cases"][case] = r
            print(
                case,
                {
                    k: np.round(np.mean(np.reshape(v, (2, -1)), 1), 3)
                    for k, v in r.items()
                },
                flush=True,
            )
    (OUT / "phase_delay.json").write_text(json.dumps(rows, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (kind, c) in enumerate(zip(VIEWS, ["#977343", "#7189ab", "#007964"])):
        vals = rows[kind]["cases"]
        for a, k, title in zip(
            ax,
            ["rmse", "timing_ns", "coverage"],
            ["Map RMSE (m/s)", "Delay MAE (ns)", "80% pixel coverage"],
        ):
            a.bar(
                np.arange(4) + 0.24 * (j - 1),
                [np.mean(r[k]) for r in vals.values()],
                0.24,
                label=kind,
                color=c,
            )
            a.set(xticks=range(4), xticklabels=list(vals), title=title)
            a.tick_params(axis="x", rotation=27, labelsize=9)
            a.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(0.8, color=".3", ls="--")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "phase_delay.png", dpi=150)


if __name__ == "__main__":
    build(generate(sys.argv[1], True))
