"""RF-conditioned residual covariance with frozen transfer across apertures."""

from pathlib import Path
import tempfile, sys, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from continuous_speed import (
    TX,
    RX,
    LEVELS,
    STEP,
    BANDS,
    maps,
    perturbation,
    compile_solver,
)
from channel_response import normalize
from protected_scores import simulate
from speed_likelihood import (
    pack,
    D,
    generate,
    fields,
    noisy,
    rotate,
    HIDDEN,
    PHANTOMS,
    OUT,
    Density,
)


def geometry(a, label):
    x = a * (0.75 if label == "Narrow" else 1.25)
    z = np.zeros_like(x) if label == "Narrow" else np.sqrt(12**2 - x**2) - 12
    return np.round(np.stack((x, z), 1) / STEP) * STEP


def propagate(solver, i, label):
    tx, rx = [geometry(a, label) for a in (TX, RX)]
    gated = True
    h = STEP
    x, z, q = maps(h, 75200 + i)
    d = perturbation(i, x, z)
    if gated:
        d *= np.sin(0.5 * np.pi * np.clip((z - 0.5) / 0.5, 0, 1)) ** 2
    nz, nx = x.shape
    dt = h / 5
    t = np.arange(round(20 / dt)) * dt
    r = (np.pi * (t - 1.6)) ** 2
    pulse = (1 - 2 * r) * np.exp(-r)
    k = (((1540 + d) / 1000) * dt / h) ** 2
    assert np.sqrt(k.max() / (1 - max(LEVELS))) < 0.60
    edge = np.minimum(10 - abs(x), 10 - abs(z - 4))
    sponge = dt * 7 * np.maximum(1 - edge / 2.5, 0) ** 3
    sensor = lambda a: np.rint((10 + a[:, 0]) / h + nx * ((6 + a[:, 1]) / h)).astype(
        np.int32
    )
    y = np.empty((len(tx), 4, len(rx), len(t)), dtype=np.float32)
    solver(
        nx,
        nz,
        len(t),
        len(tx),
        len(rx),
        sensor(tx),
        sensor(rx),
        *[
            np.ascontiguousarray(v, dtype=np.float32)
            for v in [pulse, k, q, sponge, LEVELS]
        ],
        y,
    )
    if gated:
        arrival = np.linalg.norm(tx[:, None] - rx[None, :], axis=-1) / 1.54
        y *= (
            np.sin(
                0.5 * np.pi * np.clip((t - arrival[:, None, :, None] - 2.6) / 0.6, 0, 1)
            )
            ** 2
        )
    spec = y[:, [0, 2, 3]].astype(float) @ np.exp(-2j * np.pi * t[:, None] * BANDS)
    return spec.transpose(1, 0, 2, 3)


def probe(root, label):
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)

        def one(i):
            p = root / f"rf72_{label}_{i}.npy"
            if not p.exists():
                np.save(p, propagate(solver, i, label))
            return np.load(p)

        with ThreadPoolExecutor(4) as pool:
            raw = np.stack(list(pool.map(one, [-1, *range(160, 224)])))
    return (raw[1:, 1:] - raw[0, 0]).reshape(-1, 4, 8, 12)


def aperture(key, stride):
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
        ir = mid + stride * np.arange(-4, 4)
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


def features(x):
    a = x[:, ~HIDDEN]
    p = abs(a) ** 2

    def coherence(u, v):
        return np.mean(u * v.conj(), axis=(1, 2))

    spec = p.reshape(len(a), -1, 4, 3).mean((1, 3))
    lag = coherence(a[:, :, 1:], a[:, :, :-1])
    traces = x[:, :, ::2].reshape(len(x), 4, 4, 12)
    spatial = coherence(
        traces[:, :, 1:].reshape(-1, 12, 12), traces[:, :, :-1].reshape(-1, 12, 12)
    )
    return np.column_stack(
        [
            np.log(spec.clip(1e-8)),
            p.std((1, 2)),
            p.mean(2).std(1),
            lag.real,
            lag.imag,
            spatial.real,
            spatial.imag,
        ]
    )


def experts(f, root):
    base = f.model()
    c = base.c
    eye = np.eye(len(c)) * np.trace(c) / len(c)
    # Estimate contrast-specific residual laws on the original training maps only.
    raw = generate(root, True)
    wave = np.tile((raw[1:129, 1:] - raw[0, 0]).reshape(-1, 4, 8, 12), (3, 1, 1, 1))
    y = np.tile(np.repeat(fields()[:128].reshape(128, -1), 2, 0), (3, 1))
    rng = np.random.default_rng(650)
    d = rng.uniform(-0.45, 0.45, len(wave))
    x = noisy(wave, d, rng.uniform(5, 30, len(wave)), 651, True)
    residual = pack(rotate(x, d)) - base.m - f.encode(y) @ base.b
    models = {"Source": base}
    for key, u in zip(["Low", "High"], [residual[::2], residual[1::2]]):
        models[key] = Density(base.m, base.b, 0.35 * c + 0.65 * u.T @ u / len(u))
    for k in [10, 25, 60, 100]:
        models[f"White{k}"] = Density(base.m, base.b, (1 - k / 100) * c + k / 100 * eye)
    return models


def evaluate(models, x):
    states, scores = zip(*(m.score(x) for m in models.values()))
    return np.stack(states, 1), np.stack([r["nll"] for r in scores], 1)


def design(x, mu, std):
    return np.column_stack([np.ones(len(x)), np.clip((features(x) - mu) / std, -3, 3)])


def train(a, pred, truth):
    # Optimize the squared error of the conditional mean in map space.
    err = pred - truth[:, None, :]
    gram = err @ err.transpose(0, 2, 1) / err.shape[-1]

    def objective(t):
        b = t.reshape(a.shape[1], -1)
        w = softmax(a @ b, axis=1)
        h = np.einsum("ijk,ik->ij", gram, w)
        risk = (w * h).sum(1, keepdims=True)
        grad = 2 * a.T @ (w * (h - risk)) / len(a)
        return risk.mean() + 0.25 * (t @ t), grad.ravel() + 0.5 * t

    z = minimize(
        objective, np.zeros(a.shape[1] * pred.shape[1]), method="L-BFGS-B", jac=True
    )
    if not z.success:
        raise RuntimeError(z.message)
    return z.x.reshape(a.shape[1], -1)


def mixture_nll(w, nll):
    size = int(HIDDEN.sum()) * 12
    return (
        -logsumexp(
            np.log(w, where=w > 0, out=np.full(w.shape, -np.inf)) - size * nll, axis=1
        )
        / size
    )


def run(root):
    f, (test, q, _) = simulate(root)
    models = experts(f, root)
    raw = generate(root, True)
    v = np.tile((raw[129:161, 1:] - raw[0, 0]).reshape(-1, 4, 8, 12), (6, 1, 1, 1))
    y = np.tile(np.repeat(fields()[128:160].reshape(32, -1), 2, 0), (6, 1))
    rng = np.random.default_rng(727)
    x = noisy(
        v, rng.uniform(-0.45, 0.45, len(v)), rng.uniform(5, 30, len(v)), 728, True
    )
    mu, std = features(x).mean(0), features(x).std(0).clip(1e-6)
    a = design(x, mu, std)
    pred = f.decode(evaluate(models, x)[0])
    fixed = train(a[:, :1], pred, y)
    gate = train(a, pred, y)
    rows = {}

    def compare(key, x, y):
        z, nll = evaluate(models, x)
        a = design(x, mu, std)
        w = softmax(a @ gate, axis=1)
        hard = np.eye(len(models))[w.argmax(1)]
        choices = {
            k: np.tile(row, (len(a), 1)) for k, row in zip(models, np.eye(len(models)))
        }
        choices.update(Fixed=softmax(a[:, :1] @ fixed, axis=1), Adaptive=w, Hard=hard)

        def risk(u):
            if y is None:
                return mixture_nll(u, nll)
            pred = f.decode((u[:, :, None] * z).sum(1))
            return np.sqrt(np.mean((pred - y) ** 2, axis=1))

        values = {k: risk(u) for k, u in choices.items()}
        values["Shuffled"] = np.mean([risk(rng.permutation(w)) for _ in range(100)], 0)
        rows[key] = dict(
            weights=w.tolist(), scores={k: u.tolist() for k, u in values.items()}
        )
        print(key, {k: round(u.mean(), 4) for k, u in values.items()}, flush=True)

    compare("Linear", test, q)
    for name in ["Narrow", "Convex"]:
        v = probe(root, name)
        stream = np.random.default_rng(650)
        stream.random(2 * (128 * 6 + 32 * 2))
        compare(
            name,
            noisy(
                v,
                stream.uniform(-0.45, 0.45, len(v)),
                stream.uniform(5, 30, len(v)),
                653,
                True,
            ),
            q,
        )
    for key in PHANTOMS:
        for stride in [1, 2, 3]:
            compare(key + str(stride), aperture(key, stride), None)
    (OUT / "adaptive_rf.json").write_text(
        json.dumps(
            dict(
                experts=list(models),
                mean=mu.tolist(),
                std=std.tolist(),
                fixed=fixed.tolist(),
                gate=gate.tolist(),
                rows=rows,
            ),
            allow_nan=False,
        )
    )
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (k, c) in enumerate(
        zip(
            ["Source", "Fixed", "Shuffled", "Adaptive", "Hard"],
            ["#768aa3", "#363e51", "#b09cc6", "#007964", "#bc743a"],
        )
    ):
        for b, sl, title in zip(
            ax[:2],
            [slice(None, None, 2), slice(1, None, 2)],
            ["Low contrast (m/s)", "High contrast (m/s)"],
        ):
            labels = ["Linear", "Narrow", "Convex"]
            b.bar(
                np.arange(3) + 0.16 * (j - 2),
                [np.mean(rows[key]["scores"][k][sl]) for key in labels],
                0.15,
                label=k,
                color=c,
            )
            b.set(xticks=range(3), xticklabels=labels, title=title)
        ax[2].bar(
            np.arange(3) + 0.16 * (j - 2),
            [
                np.mean([rows[key + str(s)]["scores"][k] for key in PHANTOMS])
                for s in [1, 2, 3]
            ],
            0.15,
            color=c,
        )
    ax[2].set(
        xticks=range(3),
        xticklabels=["0.2 mm", "0.4 mm", "0.6 mm"],
        title="Masked RF (nats / entry)",
    )
    for b in ax:
        b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "adaptive_rf.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
