"""Geometry-conditioned RF forward map. Paired media across five arrays."""

from pathlib import Path
import tempfile, sys, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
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
from speed_likelihood import (
    pack,
    D,
    generate,
    fields,
    noisy,
    rotate,
    OUT,
    Density,
    Forward,
)
from adaptive_rf import aperture, PHANTOMS

LAYOUTS = {
    "Linear": (1.0, 0.0),
    "Narrow": (0.75, 0.0),
    "Wide": (1.25, 0.0),
    "Convex": (1.25, 12.0),
    "Unseen": (1.0, 16.0),
}
TRAIN = list(LAYOUTS)[:-1]


def geometry(a, label):
    pitch, radius = LAYOUTS[label]
    x = a * pitch
    z = np.sqrt(radius**2 - x**2) - radius if radius else np.zeros_like(x)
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


def simulate_all(root):
    root.mkdir(exist_ok=True, parents=True)
    jobs = [
        (label, i)
        for label in list(LAYOUTS)[1:]
        for i in [-1, *range(64), *range(160, 224)]
        if label != "Unseen" or i < 0 or i >= 160
    ]
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)

        def one(args):
            name, i = args
            path = root / f"rf72_{name}_{i}.npy"
            if not path.exists():
                np.save(path, propagate(solver, i, name))

        with ThreadPoolExecutor(3) as pool:
            for j, _ in enumerate(pool.map(one, jobs)):
                if j % 32 == 0:
                    print(j, jobs[j], flush=True)


def descriptor(points):
    tx, rx = points
    # Distance in units of 0.25 mm pitch change and 0.5 mm sag change.
    return np.array(
        [
            np.diff(rx[:, 0]).mean() / 0.25,
            np.ptp(tx[:, 1]) / 0.5,
            np.ptp(rx[:, 1]) / 0.5,
        ]
    )


def coords(name):
    return descriptor([geometry(a, name) for a in (TX, RX)])


def weights(target, train):
    # Gaussian kernel regression on centered coefficients with a shared intercept.
    d = np.asarray(train)

    def rbf(x):
        return np.exp(-0.5 * ((x[..., None, :] - d) ** 2).sum(-1))

    w = np.linalg.solve(rbf(d) + 0.10 * np.eye(len(d)), rbf(np.asarray(target)))
    return w + (1 - w.sum()) / len(d)


def data(root, name, test):
    ids = range(160, 224) if test else range(64)

    def raw(i):
        path = f"map62_1_{i}.npy" if name == "Linear" else f"rf72_{name}_{i}.npy"
        return np.load(root / path)

    v = (np.stack([raw(i)[1:] for i in ids]) - raw(-1)[0]).reshape(-1, 4, 8, 12)
    if test:
        rng = np.random.default_rng(650)
        rng.random(2 * (128 * 6 + 32 * 2))
        seed = 653
    else:
        rng = np.random.default_rng(730)
        seed = 731
        v = np.tile(v, (3, 1, 1, 1))
    d = rng.uniform(-0.45, 0.45, len(v))
    x = noisy(v, d, rng.uniform(5, 30, len(v)), seed, True)
    return x, d


def learn(root, layouts=TRAIN):
    y = np.tile(np.repeat(fields()[:64].reshape(64, -1), 2, 0), (3, 1))
    a = []
    for name in layouts:
        x, d = data(root, name, False)
        a.append(pack(rotate(x, d)))
    f = Forward(a[0], y)
    z = f.encode(y)
    a = np.stack(a)
    m = a.mean(1)
    b = z.T @ (a - m[:, None]) / len(z)
    e = (a - m[:, None] - z @ b).reshape(-1, a.shape[-1])
    c = e.T @ e / len(e)
    c = 0.4 * c + 0.6 * np.eye(len(c)) * np.trace(c) / len(c)

    def model(w):
        return Density(w @ m, np.einsum("i,ijk->jk", w, b), c)

    return f, model


def run(root):
    # Base cache is the same gated full-wave simulation as the previous benchmark.
    generate(root, True)
    simulate_all(root)
    f, model = learn(root)
    q = np.repeat(fields()[160:].reshape(64, -1), 2, 0)
    z = f.encode(q)
    bank = np.array([coords(k) for k in TRAIN])
    frozen = model(np.eye(4)[0])
    pooled = model(np.full(4, 0.25))
    result = {}
    for i, name in enumerate(LAYOUTS):
        x, d = data(root, name, True)
        y = pack(rotate(x, d))
        w = weights(coords(name), bank)
        wrong = weights(
            bank[np.argmax(np.linalg.norm(bank - coords(name), axis=1))], bank
        )
        rows = {}
        for tag, m in {
            "Frozen": frozen,
            "Pooled": pooled,
            "Conditioned": model(w),
            "Distant": model(wrong),
        }.items():
            posterior, scores = m.score(x)
            rmse = np.sqrt(((f.decode(posterior) - q) ** 2).mean(1))
            pred = z @ m.b + m.m
            nmse = ((y - pred) ** 2).sum(1) / (y**2).sum(1)
            rows[tag] = dict(
                rmse=rmse.tolist(), forward=nmse.tolist(), masked=scores["nll"].tolist()
            )
            print(name, tag, rmse.mean(), nmse.mean(), scores["nll"].mean(), flush=True)
        result[name] = dict(weights=w.tolist(), distant=wrong.tolist(), scores=rows)
    for name in TRAIN:
        keep = [a for a in TRAIN if a != name]
        basis, fit = learn(root, keep)
        x, d = data(root, name, True)
        y = pack(rotate(x, d))
        w = weights(coords(name), np.stack([coords(k) for k in keep]))
        result[name]["held_weights"] = w.tolist()
        for tag, m in [("OutPool", fit(np.full(3, 1 / 3))), ("OutGeometry", fit(w))]:
            posterior, scores = m.score(x)
            rmse = np.sqrt(((basis.decode(posterior) - q) ** 2).mean(1))
            pred = basis.encode(q) @ m.b + m.m
            nmse = ((y - pred) ** 2).sum(1) / (y**2).sum(1)
            result[name]["scores"][tag] = dict(
                rmse=rmse.tolist(), forward=nmse.tolist(), masked=scores["nll"].tolist()
            )
            print(name, tag, rmse.mean(), nmse.mean(), flush=True)
    native = {}
    for stride in [1, 2, 3]:
        # Stanford frequency grid is five times higher. TX pitch is twice RX pitch.
        ir = np.arange(-4, 4) * float(stride)
        points = [
            np.column_stack([a - a.mean(), np.zeros_like(a)]) for a in [ir[::2], ir]
        ]
        w = weights(descriptor(points), bank)
        rows = {}
        for key in PHANTOMS:
            x = aperture(key, stride)
            rows[key] = {
                tag: m.score(x)[1]["nll"].tolist()
                for tag, m in {
                    "Frozen": frozen,
                    "Pooled": pooled,
                    "Conditioned": model(w),
                }.items()
            }
        native[stride] = dict(weights=w.tolist(), scores=rows)
        print(
            stride,
            w,
            [np.mean([r[tag] for r in rows.values()]) for tag in rows[key]],
            flush=True,
        )
    (OUT / "array_forward.json").write_text(
        json.dumps(
            dict(train=TRAIN, layouts=LAYOUTS, sim=result, native=native),
            allow_nan=False,
        )
    )
    plot(result, native)


def plot(sim, native):
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), layout="constrained")
    names = list(sim)
    for j, (tag, c) in enumerate(
        zip(
            ["Frozen", "Pooled", "Conditioned", "Distant"],
            ["#657a99", "#b97a4e", "#007964", "#363a56"],
        )
    ):
        for b, k, title in zip(
            ax[:2], ["forward", "rmse"], ["Forward RF error (NMSE)", "Map RMSE (m/s)"]
        ):
            vals = [np.mean(sim[n]["scores"][tag][k]) for n in names]
            b.plot(range(len(names)), vals, "o-", color=c, label=tag)
            b.set(xticks=range(5), xticklabels=names, title=title)
            b.tick_params(axis="x", labelrotation=25)
        if tag != "Distant":
            vals = [
                np.mean([v[tag] for v in group["scores"].values()])
                for group in native.values()
            ]
            ax[3].plot(range(3), vals, "o-", color=c, label=tag)
    for tag, c, lab in [
        ("OutPool", "#b97a4e", "Pooled"),
        ("OutGeometry", "#007964", "Conditioned"),
    ]:
        ax[2].plot(
            range(4),
            [np.mean(sim[n]["scores"][tag]["rmse"]) for n in TRAIN],
            "o-",
            color=c,
            label=lab,
        )
    ax[2].set(xticks=range(4), xticklabels=TRAIN, title="Excluded array (m/s)")
    ax[2].tick_params(axis="x", labelrotation=25)
    ax[3].set(
        xticks=range(3),
        xticklabels=["0.2 mm", "0.4 mm", "0.6 mm"],
        title="Stanford RF (nats / entry)",
    )
    for b in ax:
        b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "array_forward.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
