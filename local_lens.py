"""Local speed identifiability with a continuous random reflectivity prior."""

from pathlib import Path
import tempfile, json, sys
import numpy as np
from scipy.special import hankel2, softmax, ndtri
from scipy.stats import qmc
import matplotlib.pyplot as plt
from moving_support import (
    H,
    LEVELS,
    ROI,
    TX,
    RX,
    medium,
    compile_solver,
    calibration,
    TRAIN,
    N,
    OUT,
    fit_kernel,
)
from independent_wave import BANDS
from shared_emissions import templates, integrate


def lenses(x, z):
    return np.stack(
        [
            a * np.exp(-0.5 * ((x - c) ** 2 / 1.05**2 + (z - 2.55) ** 2 / 0.65**2))
            for a, c in [(0, 0), (-100, -1.35), (-100, 1.35), (100, -1.35), (100, 1.35)]
        ]
    )


def simulate(solver, i):
    x, z, q = medium(i)
    nz, nx = x.shape
    dt = H / 5
    t = np.arange(1000) * dt
    r = (np.pi * (t - 1.6)) ** 2
    pulse = (1 - 2 * r) * np.exp(-r)
    cb = (1540 + lenses(x, z)[i % 5]) / 1000
    k = (cb * dt / H) ** 2
    edge = np.minimum(10 - abs(x), 10 - abs(z - 4))
    sponge = dt * 7 * np.maximum(1 - edge / 2.5, 0) ** 3
    sensor = lambda d: np.rint((10 + d) / H + nx * round(6 / H)).astype(np.int32)
    y = np.empty((len(TX), 4, len(RX), len(t)), dtype=np.float32)
    solver(
        nx,
        nz,
        len(t),
        len(TX),
        len(RX),
        sensor(TX),
        sensor(RX),
        *[
            np.ascontiguousarray(v, dtype=np.float32)
            for v in [pulse, k, q, sponge, LEVELS]
        ],
        y,
    )
    return (
        np.fft.rfft(y[:, 2:].astype(float) - y[:, 0:1], axis=-1)
        .transpose(1, 0, 2, 3)
        .astype(np.complex64)
    )


def generate(root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)
        for i in range(N):
            p = root / f"lens61_{i}.npy"
            if not p.exists():
                np.save(p, simulate(solver, i))
            if i % 10 == 9:
                print(i + 1, flush=True)
    return np.stack([np.load(root / f"lens61_{i}.npy") for i in range(N)])


def basis():
    x, z, _ = medium(0)
    x, z = x[ROI].ravel(), z[ROI].ravel()

    def green(a):
        u = (np.arange(32) + 0.5) / 32
        d = np.hypot(x - a[:, None], z)
        cx = a[:, None, None] + (x - a[:, None])[..., None] * u
        tau = d * (1000 / (1540 + lenses(cx, z[:, None] * u))).mean(-1)
        return hankel2(0, 2 * np.pi * BANDS[:, None, None] * tau[:, None])

    return (
        green(TX)[:, :, :, None]
        * green(RX)[:, :, None, :]
        * (1000 / (1540 + lenses(x, z)))[:, None, None, None] ** 2
    ).reshape(5, 3, 4, 8, -1)


def continuous(Q, rank=8, order=6):
    # Logistic-normal power on the grid, with a pooled floor. Learn both
    # eigenimages and coefficient scales from training maps only.
    power, bank = templates(Q)
    logs = np.log(np.maximum((bank - 0.2 * power) / 0.8, 1.0e-4 * power.max()))
    mu = logs.mean(0)
    _, s, V = np.linalg.svd(logs - mu, full_matrices=False)
    z = ndtri(qmc.Sobol(rank, scramble=True, seed=610).random_base2(order))
    h = mu + (z * s[:rank] / np.sqrt(len(Q) - 1)) @ V[:rank]
    return 0.2 * power + 0.8 * power.sum() * softmax(h, 1)


def combine(ev, p, m):
    w = softmax(ev, 1)
    return np.einsum("bs,bsc->bc", w, p), np.einsum("bs,bsp->bp", w, m)


def metrics(p, m, q, i):
    z, x = np.mgrid[1:4.01:0.1, -4:4.01:0.1]
    field = lenses(x, z).reshape(5, -1)
    err = p @ field - field[i]
    truth = p[np.arange(len(i)), i]
    return dict(
        correct=(p.argmax(1) == i).astype(int).tolist(),
        bits=np.log2((5 * truth).clip(1.0e-100)).tolist(),
        rms=np.sqrt((err**2).mean(1)).tolist(),
        relative=(np.linalg.norm(m - q, axis=1) / np.linalg.norm(q, axis=1)).tolist(),
        prob=p.tolist(),
    )


def run(raw):
    Q = np.array([medium(i)[2][ROI] for i in range(len(raw))])
    q = Q.reshape(len(Q), -1)
    idx = np.arange(len(raw)) % 5
    i = idx[TRAIN:]
    qt = q[TRAIN:]
    width = fit_kernel(Q[:TRAIN])
    power, bank = templates(Q[:TRAIN])
    cont = continuous(Q[:TRAIN], order=7)
    full = basis()
    rows = []
    for j in range(2):
        G, Y = calibration(full, raw[:, j], list(range(4)), idx, q[:TRAIN])
        row = {}
        # Oracle supplies the test reflectivity to the same approximate operator.
        err = Y[:, None] - np.einsum("cdp,bp->bcd", G, qt)
        p = softmax(-0.5 * (err**2).sum(2), 1)
        row["Oracle"] = metrics(p, qt, qt, i)
        row["Chance"] = metrics(np.full_like(p, 0.2), 0 * qt, qt, i)
        for tag, scales in [
            ("Pooled", power[None]),
            ("Discrete", bank),
            ("Continuous", cont),
        ]:
            table = integrate(G, Y, scales, width)
            p, m = combine(*table)
            row[tag] = metrics(p, m, qt, i)
            if tag == "Continuous":
                for count in (32, 64):
                    half, mhalf = combine(*(v[:, :count] for v in table))
                    row[tag + str(count)] = metrics(half, mhalf, qt, i)
                    row[tag]["tv" + str(count)] = (0.5 * abs(p - half).sum(1)).tolist()
        for name, v in row.items():
            print(
                j,
                name,
                {
                    k: np.round([np.mean(t), np.mean(t[:20]), np.mean(t[20:])], 4)
                    for k, t in v.items()
                    if k != "prob"
                },
                flush=True,
            )
        rows.append(row)
    (OUT / "local_lens.json").write_text(
        json.dumps(dict(rows=rows, truth=i.tolist()), allow_nan=False)
    )
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for a, key, title in zip(
        ax,
        ["relative", "correct", "rms"],
        ["Relative reflectivity error", "Correct lens state", "Local speed RMSE (m/s)"],
    ):
        for j, r in enumerate(rows):
            tags = ["Pooled", "Discrete", "Continuous"] + (
                [] if key == "relative" else ["Oracle"]
            )
            a.bar(
                np.arange(len(tags)) + 0.37 * (j - 0.5),
                [np.mean(r[k][key]) for k in tags],
                0.36,
                color=["#327893", "#cf7645"][j],
                label=["2%", "15%"][j],
            )
        a.set(title=title, xticks=range(len(tags)), xticklabels=tags)
        a.tick_params(axis="x", labelsize=9)
        a.spines[["top", "right"]].set_visible(False)
        if key != "relative":
            a.axhline(
                np.mean(rows[0]["Chance"][key]),
                ls="--",
                color=".35",
                label="Uniform prior",
            )
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "local_lens.png", dpi=165)


if __name__ == "__main__":
    run(generate(sys.argv[1]))
