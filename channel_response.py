"""Simulated channel response marginalization with a masked Stanford RF transfer test."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from phase_delay import (
    Expert,
    rotate,
    real,
    generate,
    fields,
    TRAIN,
    TEST,
    N,
    BANDS,
    OUT,
)
from unknown_response import draws

TAU = np.linspace(-0.5, 0.5, 21)
I, J = np.indices((4, 8))
HIDDEN = (J % 2 == 1) & (((J // 2 - I) % 4) < 2)
PHANTOMS = ["SATS", "S4", "S5"]


def channels(n, rng):
    # Independent per-TX and per-RX effects with mean timing removed in each bank.
    def bank(shape, axis):
        dt = rng.normal(0, 0.06, shape)
        dt -= dt.mean(axis, keepdims=True)
        a = rng.normal(0, 0.18, shape) + rng.normal(0, 0.4, shape) * (BANDS - 0.85)
        return np.exp(a - 2j * np.pi * dt * BANDS)

    return bank((n, 4, 1, 1), 1) * bank((n, 1, 8, 1), 2)


def normalize(x):
    rms = np.sqrt(np.mean(abs(x[:, ~HIDDEN]) ** 2, axis=(1, 2)))
    return x / rms[:, None, None, None].clip(1e-14)


def noisy(x, d, snr, seed, variable):
    rng = np.random.default_rng(seed)
    h = channels(len(x), rng)
    z = rotate(x, -d)
    if variable:
        z = z * h
    w = (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)) / np.sqrt(2)
    a = np.sqrt(np.mean(abs(z[:, ~HIDDEN]) ** 2, axis=(1, 2))) * 10.0 ** (-snr / 20)
    return normalize(z + w * a[:, None, None, None])


def native(key):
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
    tiles = []
    for mid in [56, 72, 88, 104, 120, 136]:
        ir = np.arange(mid - 4, mid + 4)
        it = ir[::2]
        assert not np.isin(ir[HIDDEN.any(0)], it).any()
        for depth in [10, 15, 20, 25]:
            t0 = 2 * depth / 1.54
            time = np.arange(raw.shape[1]) * 1.0e6 / fs
            u = time[None, :] + init[it, None] * 1.0e6 - t0
            win = np.where(abs(u) < 2, 0.5 + 0.5 * np.cos(np.pi * u / 2), 0)
            wave = win[..., None] * np.exp(-2j * np.pi * u[..., None] * (5 * BANDS))
            a = np.einsum("itj,itf->ijf", raw[it][:, :, ir], wave)
            tiles.append(a)
    return normalize(np.stack(tiles))


def train(x, y, dt):
    z = rotate(x, dt)
    return Expert(real(z[:, ~HIDDEN]), np.column_stack([y, real(z[:, HIDDEN])]))


def components(net, x):
    mu, ll = zip(*(net.infer(real(rotate(x, d)[:, ~HIDDEN])) for d in TAU))
    return np.stack(mu, 1), np.stack(ll, 1)


def hidden_mean(mu, w, size):
    a, b = np.split(mu[:, :, size:], 2, 2)
    z = (a + 1j * b).reshape(len(w), len(TAU), -1, len(BANDS))
    phase = np.exp(-2j * np.pi * TAU[:, None] * BANDS)
    return np.einsum("nt,ntpf,tf->npf", w, z, phase)


def tune(net, x, y):
    mu, ll = components(net, x)

    def cost(temp):
        m = np.einsum("nt,ntp->np", softmax(ll / temp, 1), mu[:, :, : y.shape[1]])
        return np.mean((m - y) ** 2)

    return min([1, 4, 16, 64, 256, 1024], key=cost)


def predict(net, x, temp, size):
    mu, ll = components(net, x)
    w = softmax(ll / temp, 1)
    rf = hidden_mean(mu, w, size)
    m = np.einsum("nt,ntp->np", w, mu[:, :, :size])
    return rf, m, mu, w


def test(net, temp, x, y=None):
    size = net.y.size - 2 * HIDDEN.sum() * len(BANDS)
    rf, m, mu, w = predict(net, x, temp, size)
    truth = x[:, HIDDEN]
    err = np.sum(abs(rf - truth) ** 2, (1, 2)) / np.sum(abs(truth) ** 2, (1, 2))
    r = dict(nmse=err.tolist(), rms_offset=np.sqrt((m * m).mean(1)).tolist())
    if y is not None:
        sim = draws([net] * len(TAU), mu, w, 32, 650)[:, :, :size]
        norm = lambda a: np.sqrt((a * a).mean(-1))
        r["rmse"] = norm(m - y).tolist()
        r["energy"] = (
            norm(sim - y).mean(0) - 0.5 * norm(sim[:16] - sim[16:]).mean(0)
        ).tolist()
    return r


def reference(bank, key):
    # Learn per-band complex regression on the other two phantoms only.
    x = bank[key]
    train = np.concatenate([v for k, v in bank.items() if k != key])
    a, b = train[:, ~HIDDEN], train[:, HIDDEN]
    y = x[:, HIDDEN]
    pred = np.empty_like(y)
    for k in range(len(BANDS)):
        u = a[:, :, k]
        gram = u.conj().T @ u
        lam = 0.1 * gram.trace().real / len(gram)
        coef = np.linalg.solve(gram + lam * np.eye(len(gram)), u.conj().T @ b[:, :, k])
        pred[:, :, k] = x[:, ~HIDDEN, k] @ coef
    return (np.sum(abs(pred - y) ** 2, (1, 2)) / np.sum(abs(y) ** 2, (1, 2))).tolist()


def run(root):
    raw = generate(root, True)
    u = raw[1:, 1:] - raw[0, 0]
    y = fields().reshape(N, -1)
    rng = np.random.default_rng(650)

    def split(sl, k):
        a = np.tile(u[sl].reshape(-1, 4, 8, 12), (k, 1, 1, 1))
        return (
            a,
            np.tile(np.repeat(y[sl], 2, 0), (k, 1)),
            rng.uniform(-0.45, 0.45, len(a)),
            rng.uniform(5, 30, len(a)),
        )

    a, b, d, s = split(slice(0, TRAIN), 3)
    v, t, h, l = split(slice(TRAIN, TEST), 1)
    p, q, r, w = split(slice(TEST, None), 1)
    cases = {k: native(k) for k in PHANTOMS}
    rows = {}
    for tag in ["Common", "Channels"]:
        c = tag == "Channels"
        net = train(noisy(a, d, s, 651, c), b, d)
        temp = tune(net, noisy(v, h, l, 652, c), t)
        print(tag, temp, flush=True)
        data = {}
        for name, obs in [
            ("Shared", noisy(p, r, w, 653, False)),
            ("Variable", noisy(p, r, w, 653, True)),
            *cases.items(),
        ]:
            out = test(net, temp, obs, q if name in ("Shared", "Variable") else None)
            data[name] = out
            print(name, {k: round(np.mean(z), 5) for k, z in out.items()}, flush=True)
        rows[tag] = dict(temp=temp, scores=data)
    controls = {k: reference(cases, k) for k in cases}
    print("Other phantoms", {k: np.mean(v) for k, v in controls.items()})
    (OUT / "channel_response.json").write_text(
        json.dumps(dict(models=rows, controls=controls), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(zip(rows, ["#758baa", "#007964"])):
        for a, k, title, names in zip(
            ax,
            ["rmse", "nmse", "nmse"],
            ["Simulated speed RMSE (m/s)", "Simulated RF NMSE", "Stanford RF NMSE"],
            [["Shared", "Variable"]] * 2 + [PHANTOMS],
        ):
            a.bar(
                np.arange(len(names)) + 0.34 * (j - 0.5),
                [np.mean(rows[tag]["scores"][n][k]) for n in names],
                0.34,
                color=c,
                label=tag,
            )
            a.set(xticks=range(len(names)), xticklabels=names, title=title)
            a.spines[["top", "right"]].set_visible(False)
            if k == "nmse":
                a.axhline(1, color=".3", ls="--")
    ax[2].scatter(
        range(3),
        [np.mean(controls[k]) for k in PHANTOMS],
        s=400,
        marker="_",
        color="black",
        label="Other phantoms",
        zorder=4,
    )
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "channel_response.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
