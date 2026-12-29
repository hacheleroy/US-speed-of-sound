"""Differentiate through speed inversion and calibrate local sensitivity on full waves."""

from pathlib import Path
import tempfile, sys, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import matplotlib.pyplot as plt
from array_forward import (
    TX,
    RX,
    LEVELS,
    STEP,
    BANDS,
    maps,
    perturbation,
    compile_solver,
    geometry,
    coords,
    weights,
    LAYOUTS,
    TRAIN,
    simulate_all,
    data,
    generate,
    fields,
    rotate,
    pack,
    D,
    Forward,
    Density,
    noisy,
    OUT,
)
from continuous_speed import ROI
from channel_response import TAU


def local(x, z, i):
    a = i if i < 8 else i - 8
    cx = (-2.1 + 0.6 * a) if i < 8 else (-1.9 + 0.75 * a)
    cz = 2.15 + 0.6 * (a % 2) if i < 8 else 2.4 + 0.22 * np.cos(a)
    return 30 * np.exp(-0.5 * (((x - cx) / 0.68) ** 2 + ((z - cz) / 0.43) ** 2))


def pulse(solver, j, label, sign, *, background=None):
    i = (28 + j if j < 8 else 160 + j) if background is None else background
    tx, rx = [geometry(a, label) for a in (TX, RX)]
    gated = True
    h = STEP
    x, z, q = maps(h, 75200 + i)
    d = perturbation(i, x, z) + sign * local(x, z, j)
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


def paired_cache(root):
    root.mkdir(exist_ok=True, parents=True)
    jobs = [
        (name, j, sign)
        for name in LAYOUTS
        for j in range(14)
        if j >= 8 or name in TRAIN
        for sign in [-1, 1]
    ]
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)

        def one(job):
            name, j, sign = job
            path = root / f"pair74_{name}_{j}_{sign}.npy"
            if not path.exists():
                np.save(path, pulse(solver, j, name, sign))

        with ThreadPoolExecutor(3) as pool:
            for i, _ in enumerate(pool.map(one, jobs)):
                if i % 16 == 0:
                    print(i, jobs[i], flush=True)


from array_forward import learn, aperture, PHANTOMS


def paired(root, name, test):
    ids = range(8, 14) if test else range(8)
    base = np.load(
        root / ("map62_1_-1.npy" if name == "Linear" else f"rf72_{name}_-1.npy")
    )[0]

    def wave(sign):
        return (
            np.stack([np.load(root / f"pair74_{name}_{j}_{sign}.npy")[1:] for j in ids])
            - base
        ).reshape(-1, 4, 8, 12)

    x, z, _ = maps(STEP, 75200)
    delta = 2 * np.repeat(np.stack([local(x, z, j)[ROI].ravel() for j in ids]), 2, 0)
    rng = np.random.default_rng(744 + test)
    d = rng.uniform(-0.45, 0.45, len(delta))
    snr = rng.uniform(5, 30, len(delta))
    # Paired draws share channel responses, delay and standard noise variates.
    return [noisy(wave(sign), d, snr, 746 + test, True) for sign in [-1, 1]], d, delta


def posterior(x, b, p):
    # Batch over geometries. Equivalent to Gaussian conditioning at fixed delay.
    gain = p @ b.transpose(-1, -2)
    a = b @ gain + torch.eye(b.shape[-2], dtype=b.dtype)
    return (x @ gain) @ torch.linalg.inv(a)


def prep(root):
    f, operator = learn(root)
    base = [operator(row) for row in np.eye(4)]
    c = base[0].c
    coords_train = np.array([coords(k) for k in TRAIN])
    w = np.stack([weights(coords(n), coords_train) for n in TRAIN])
    m = np.stack([o.m for o in base])
    b = np.stack([o.b for o in base])
    a = []
    u = []
    for name in TRAIN:
        x, d = data(root, name, False)
        a.append(pack(rotate(x, d)))
        (neg, pos), d, delta = paired(root, name, False)
        u.append(pack(rotate(pos, d)) - pack(rotate(neg, d)))
    y = np.tile(np.repeat(fields()[:64].reshape(64, -1), 2, 0), (3, 1))
    # A speed difference has no intercept.
    dz = f.encode(delta + f.offset)
    batch = [
        w,
        b,
        np.stack(a) - (w @ m)[:, None],
        np.stack(u),
        f.encode(y),
        dz,
        delta,
        f.basis,
        np.linalg.inv(c[:D, :D]),
    ]
    return (
        f,
        m,
        c,
        coords_train,
        [torch.tensor(a, dtype=torch.float32) for a in batch],
        b,
    )


def optimize(batch, sensitivity):
    w, b0, x, dx, z, dz, target, basis, p = batch
    b = b0.clone().requires_grad_()
    opt = torch.optim.Adam([b], lr=0.002)
    history = []
    for step in range(90):
        fit = torch.einsum("ab,bcd->acd", w, b)
        joint = torch.cat([x, dx], 1)
        a = posterior(joint[:, :, :D], fit[:, :, :D], p)
        zhat, dhat = torch.split(a, [x.shape[1], dx.shape[1]], dim=1)
        forward = (x - z @ fit).square().mean() / x.square().mean()
        inverse = ((zhat - z) @ basis).square().mean() / (z @ basis).square().mean()
        local_rf = (dx - dz @ fit).square().mean() / dx.square().mean()
        local_map = (dhat @ basis - target).square().mean() / target.square().mean()
        penalty = (b - b0).square().mean() / b0.square().mean()
        loss = forward + inverse + 0.15 * penalty + sensitivity * (local_rf + local_map)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == 89:
            history.append(
                [
                    step,
                    *[
                        float(v.detach())
                        for v in (forward, inverse, local_rf, local_map, penalty)
                    ],
                ]
            )
    return b.detach().numpy(), history


def relative(pred, y):
    return ((pred - y) ** 2).sum(1) / (y * y).sum(1)


def run(root):
    torch.set_num_threads(1)
    generate(root, True)
    simulate_all(root)
    paired_cache(root)
    f, m, c, bank, batch, b0 = prep(root)
    models = {"Forward": b0}
    history = {}
    for name, strength in [("Joint", 0.0), ("Sensitive", 0.5)]:
        models[name], history[name] = optimize(batch, strength)
        print(name, history[name][-1], flush=True)

    def density(name, tag):
        w = weights(coords(name), bank)
        return Density(w @ m, np.einsum("i,ijk->jk", w, models[tag]), c)

    q = np.repeat(fields()[160:].reshape(64, -1), 2, 0)
    z = f.encode(q)
    rows = {}
    for name in LAYOUTS:
        x, d = data(root, name, True)
        y = pack(rotate(x, d))
        (neg, pos), dp, delta = paired(root, name, True)
        diff = pack(rotate(pos, dp)) - pack(rotate(neg, dp))
        dz = f.encode(delta + f.offset)
        rows[name] = {}
        for tag in models:
            model = density(name, tag)
            est, scores = model.score(x)
            rmse = np.sqrt(((f.decode(est) - q) ** 2).mean(1))
            pred = z @ model.b + model.m
            plus, minus = np.split(model.score(np.concatenate([pos, neg]))[0], 2)
            recovered = (plus - minus) @ f.basis
            vals = dict(
                rmse=rmse,
                forward=relative(pred, y),
                masked=scores["nll"],
                local_rf=relative(dz @ model.b, diff),
                local_map=relative(recovered, delta),
                gain=(recovered * delta).sum(1) / (delta * delta).sum(1),
            )
            rows[name][tag] = {k: v.tolist() for k, v in vals.items()}
            print(
                name,
                tag,
                *[round(float(a.mean()), 5) for a in vals.values()],
                flush=True,
            )
    # First virtual pitch only, same normalized pitch as Linear.
    native = {}
    fitted = {tag: density("Linear", tag) for tag in models}
    for key in PHANTOMS:
        tile = aperture(key, 1)
        native[key] = {
            tag: op.score(tile)[1]["nll"].tolist() for tag, op in fitted.items()
        }
    (OUT / "joint_array.json").write_text(
        json.dumps(dict(history=history, rows=rows, native=native), allow_nan=False)
    )
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(["Forward", "Joint", "Sensitive"], ["#657a99", "#b97a4e", "#007964"])
    ):
        for b, key, title in zip(
            ax,
            ["rmse", "local_rf", "local_map"],
            ["Map RMSE (m/s)", "RF difference (NMSE)", "Local map difference (NMSE)"],
        ):
            values = [np.mean(v[tag][key]) for v in rows.values()]
            b.scatter(np.arange(5) + 0.18 * (j - 1), values, s=38, label=tag, color=c)
            b.set(xticks=range(5), xticklabels=list(rows), title=title)
            b.tick_params(axis="x", labelrotation=20)
            b.spines[["top", "right"]].set_visible(False)
    for b in ax[1:]:
        b.axhline(1, color="#333333", ls="--", lw=0.8)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "joint_array.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
