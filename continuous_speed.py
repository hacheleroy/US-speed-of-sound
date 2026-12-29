"""Continuous conditional speed fields from paired full-wave pulse-echo simulations."""

import json, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.linalg import cho_solve
import matplotlib.pyplot as plt
from independent_wave import maps, LEVELS, TX, RX, OUT, compile_solver

N = 224
TRAIN = 128
TEST = 160
STEP = 0.125
ROI = np.s_[56:81, 48:113]
BANDS = np.arange(6, 29, 2) / 20


def perturbation(i, x, z):
    if i < 0:
        return np.zeros_like(x)
    rng = np.random.default_rng(62000 + i)

    def blob(cx):
        cz = rng.uniform(1.95, 3.05)
        theta = rng.uniform(-0.85, 0.85)
        u = (x - cx) * np.cos(theta) + (z - cz) * np.sin(theta)
        v = -(x - cx) * np.sin(theta) + (z - cz) * np.cos(theta)
        a, b = rng.uniform(0.65, 1.35), rng.uniform(0.32, 0.68)
        amp = rng.choice([-1, 1]) * rng.uniform(40, 120)
        return amp * np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2))

    if i < 192:
        return blob(rng.uniform(-2.2, 2.2))
    return blob(rng.uniform(-2.2, -1.2)) + blob(rng.uniform(1.2, 2.2))


def simulate(solver, i, gated=False):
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
    sensor = lambda a: np.rint((10 + a) / h + nx * round(6 / h)).astype(np.int32)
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
    if gated:
        arrival = abs(TX[:, None] - RX[None, :]) / 1.54
        y *= (
            np.sin(
                0.5 * np.pi * np.clip((t - arrival[:, None, :, None] - 2.6) / 0.6, 0, 1)
            )
            ** 2
        )
    spec = y[:, [0, 2, 3]].astype(float) @ np.exp(-2j * np.pi * t[:, None] * BANDS)
    return spec.transpose(1, 0, 2, 3)


def generate(root, gated=False):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)

        def one(i):
            p = (
                root / f"map62_{int(gated)}_{i}.npy"
                if gated
                else root / f"map62_{i}.npy"
            )
            if not p.exists():
                np.save(p, simulate(solver, i, gated))
            if i % 16 == 15:
                print(i + 1, flush=True)
            return np.load(p)

        with ThreadPoolExecutor(max_workers=4) as executor:
            return np.stack(list(executor.map(one, range(-1, N))))


def fields():
    x, z, _ = maps(STEP, 75200)
    return np.stack([perturbation(i, x, z)[ROI] for i in range(N)])


def conditional(train_x, train_y, x, ridge):
    # Regularized empirical joint Gaussian in training-sample coordinates.
    # An observation nugget proportional to the mean squared RF norm
    # stabilizes conditioning. Each sample has an entire correlated field.
    n = len(train_x)
    X = train_x - train_x.mean(0)
    Y = train_y - train_y.mean(0)
    A = X @ X.T
    penalty = ridge * np.trace(A) / n
    chol = np.linalg.cholesky(A + penalty * np.eye(n))
    weight = cho_solve((chol, True), X @ (x - train_x.mean(0)).T)
    mu = train_y.mean(0) + weight.T @ Y
    root = np.sqrt(penalty / (n - 1)) * np.linalg.solve(chol, Y)
    return mu, root


def draw(mu, root, k, seed):
    return (
        mu + np.random.default_rng(seed).standard_normal((k, len(mu), len(root))) @ root
    )


def metrics(y, m, root):
    sd = np.linalg.norm(root, axis=0)
    e = abs(m - y)
    return dict(
        rmse=np.sqrt((e**2).mean(1)).tolist(),
        coverage=(e <= 1.28155157 * sd).mean(1).tolist(),
        width=float(2 * 1.28155157 * sd.mean()),
        peak_error=abs(abs(m).max(1) - abs(y).max(1)).tolist(),
        sign=(
            np.take_along_axis(m, abs(y).argmax(1)[:, None], axis=1).ravel()
            * np.take_along_axis(y, abs(y).argmax(1)[:, None], axis=1).ravel()
            > 0
        )
        .astype(int)
        .tolist(),
    )


def fit(x, y):
    # Select RF noise on the validation maps. Calibrate pixelwise width there.
    grid = [0.0001, 0.001, 0.01, 0.1, 1, 10]
    candidates = [conditional(x[:TRAIN], y[:TRAIN], x[TRAIN:], r) for r in grid]
    v = TEST - TRAIN
    losses = [np.mean((m[:v] - y[TRAIN:TEST]) ** 2) for m, _ in candidates]
    best = np.argmin(losses)
    m, root = candidates[best]
    scale = (
        np.quantile(
            abs(m[:v] - y[TRAIN:TEST]) / np.linalg.norm(root, axis=0).clip(1.0e-6), 0.8
        )
        / 1.28155157
    )
    return (
        m[v:],
        root * scale,
        dict(ridge=grid[best], scale=float(scale), validation=losses),
    )


def run(raw, gated):
    f = fields()
    y = f.reshape(N, -1)
    rows = []
    for j in (1, 2):
        prior = (y[:TRAIN] - y[:TRAIN].mean(0)) / np.sqrt(TRAIN - 1)
        row = {
            "Prior": metrics(
                y[TEST:], np.broadcast_to(y[:TRAIN].mean(0), y[TEST:].shape), prior
            )
        }
        for tag, u in [
            ("Matched", raw[1:, j] - raw[1:, 0]),
            ("Full", raw[1:, j] - raw[0, 0]),
            ("Gated", gated[1:, j] - gated[0, 0]),
        ]:
            x = np.stack([u.real, u.imag], -1).reshape(N, -1)
            mu, root, config = fit(x, y)
            row[tag] = dict(**metrics(y[TEST:], mu, root), **config)
            if tag == "Gated":
                idx = np.array([0, 32])
                example = np.stack(
                    [y[TEST:][idx], mu[idx], draw(mu[idx], root, 1, 62)[0]]
                )
        for key, d in row.items():
            print(
                j,
                key,
                d.get("ridge"),
                d["width"],
                {
                    k: np.round(np.mean(np.reshape(d[k], (2, 32)), 1), 4)
                    for k in ["rmse", "coverage", "peak_error", "sign"]
                },
            )
        rows.append(row)
    (OUT / "continuous_speed.json").write_text(
        json.dumps(dict(rows=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(
        2,
        4,
        figsize=(11, 4.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1, 1.3]},
    )
    for i in range(2):
        for j, title in enumerate(
            ["True speed offset", "Posterior mean", "Joint draw"]
        ):
            a = ax[i, j]
            im = a.imshow(
                example[j, i].reshape(f.shape[1:]),
                extent=(-4, 4, 4, 1),
                aspect="auto",
                vmin=-100,
                vmax=100,
                cmap="RdBu_r",
            )
            if not i:
                a.set_title(title)
            if j == 0:
                a.set_ylabel(["Single · z (mm)", "Double · z (mm)"][i])
            if i:
                a.set_xlabel("x (mm)")
        a = ax[i, -1]
        for j, r in enumerate(rows):
            tags = ["Prior", "Matched", "Full", "Gated"]
            a.bar(
                np.arange(4) + 0.36 * (j - 0.5),
                [np.mean(r[k]["rmse"][i * 32 : (i + 1) * 32]) for k in tags],
                0.35,
                color=["#4281a1", "#c26d33"][j],
                label=["2%", "15%"][j],
            )
        a.tick_params(axis="x", labelsize=9)
        a.set(xticks=range(4), xticklabels=tags, title="Map RMSE (m/s)")
        a.spines[["top", "right"]].set_visible(False)
    fig.colorbar(
        im,
        ax=ax[:, :3],
        orientation="horizontal",
        label="Speed offset (m/s) at 15% contrast",
        shrink=0.75,
    )
    fig.legend(
        *ax[0, 3].get_legend_handles_labels(),
        loc="outside lower right",
        ncol=2,
        frameon=False,
    )
    fig.savefig(OUT / "continuous_speed.png", dpi=150)


if __name__ == "__main__":
    run(generate(sys.argv[1]), generate(sys.argv[1], True))
