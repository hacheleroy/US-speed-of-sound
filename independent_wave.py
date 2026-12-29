"""Audit coherent reflection predictions against an independent 2-D time solver."""

import ctypes as ct
import json, tempfile, subprocess
from pathlib import Path
import numpy as np
from scipy.special import hankel2
import matplotlib.pyplot as plt

OUT = Path("results/continuous")
TX = np.array([-3.0, -1.0, 1.0, 3.0])
RX = np.arange(-3.5, 4.0)
LEVELS = np.array([0.02, 0.15])
CAND = np.arange(1440.0, 1681.0, 5.0)
BANDS = np.array([0.75, 1.0, 1.25])  # MHz, distances in mm and times in microseconds


def compile_solver(folder):
    lib = Path(folder) / "wave.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffast-math",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("acoustic_fd.cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    solve = ct.CDLL(str(lib)).solve
    solve.restype = None
    solve.argtypes = (
        [ct.c_int] * 5
        + [np.ctypeslib.ndpointer(dtype="int32", flags="C_CONTIGUOUS")] * 2
        + [np.ctypeslib.ndpointer(dtype="float32", flags="C_CONTIGUOUS")] * 6
    )
    return solve


def lens(x, z):
    return np.exp(-0.5 * ((x - 0.65) ** 2 / 1.45**2 + (z - 2.55) ** 2 / 0.65**2))


def maps(h, seed):
    z, x = np.mgrid[-6 : 14 + h * 0.25 : h, -10 : 10 + h * 0.25 : h]
    rng = np.random.default_rng(seed)
    q = np.zeros_like(x)
    for a, b, v in zip(
        rng.uniform(-3.0, 3.0, 15),
        rng.uniform(5.0, 8.0, 15),
        rng.choice([-1.0, 1.0], 15),
    ):
        q += v * np.exp(-0.5 * ((x - a) ** 2 + (z - b) ** 2) / 0.16**2)
    q[abs(q) < 1.0e-5] = 0
    return x, z, q / abs(q).max()


def solve_fields(solver, h, seed, c, peak, levels=LEVELS):
    if len(levels) != 2 or not (0 < h <= 0.25):
        raise ValueError("two contrasts and a valid grid required")
    x, z, q = maps(h, seed)
    nz, nx = x.shape
    dt = h / 5
    t = np.arange(round(20 / dt)) * dt
    r = (np.pi * (t - 1.6)) ** 2
    pulse = (1 - 2 * r) * np.exp(-r)
    cb = (c + peak * lens(x, z)) / 1000
    k = (cb * dt / h) ** 2
    assert np.sqrt(k.max() / (1 - max(levels))) < 0.60
    edge = np.minimum(10 - abs(x), 10 - abs(z - 4))
    sponge = dt * 7 * np.maximum(1 - edge / 2.5, 0) ** 3
    sensor = lambda d: np.rint((10 + d) / h + nx * round(6 / h)).astype(np.int32)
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
            for v in [pulse, k, q, sponge, levels]
        ],
        y,
    )
    traces = y[:, 2:].astype(float) - y[:, 0:1]
    direct = y[:, 1].astype(float)
    phase = np.exp(-2j * np.pi * t[:, None] * BANDS)
    # Only the simulated scattered field is scored. No direct arrival.
    return (traces @ phase).transpose(1, 3, 0, 2), (direct @ phase).transpose(2, 0, 1)


def predict(h, seed, peak, candidates=CAND):
    # Independent first Born model using 2-D outgoing Green functions.
    # Integrate slowness along straight paths through the known lens.
    x, z, q = maps(h, seed)
    keep = q != 0.0
    x, z, q = x[keep], z[keep], q[keep]

    def path(points):
        off = points[:, None]
        length = np.hypot(x - off, z)
        u = (np.arange(32) + 0.5) / 32
        d = peak * lens(off[..., None] + (x - off)[..., None] * u, z[:, None] * u)
        return length, d

    paths = [path(points) for points in [TX, RX]]
    out = []
    for c in candidates:
        greens = []
        for length, d in paths:
            delay = length * (1000 / (c + d)).mean(-1)
            greens.append(hankel2(0, 2 * np.pi * BANDS[:, None, None] * delay))
        k2 = (1000 / (c + peak * lens(x, z))) ** 2
        out.append((greens[0] * (q * k2)) @ greens[1].transpose(0, 2, 1))
    return np.array(out)


def discrepancy(pred, truth):
    # One complex gain for all TX/RX channels of each frequency.
    a = pred.reshape(*pred.shape[:-2], -1)
    b = truth.reshape(*truth.shape[:-2], -1)
    gain = (a.conj() * b).sum(-1, keepdims=True) / (abs(a) ** 2).sum(
        -1, keepdims=True
    ).clip(1.0e-30)
    return np.sqrt(
        (((abs(a * gain - b) ** 2).sum(-1)) / (abs(b) ** 2).sum(-1).clip(1.0e-30)).mean(
            -1
        )
    )


def phase_covariance(peak):
    # Previous independent complex-site prior on a 17 x 3 support. Profile
    # no spatial phase from the simulation. The lens geometry is given.
    x, z = np.meshgrid(np.linspace(-3, 3, 17), [5.0, 6.5, 8.0])
    x, z = x.ravel(), z.ravel()

    def delays(ids):
        a = ids[:, None]
        u = (np.arange(32) + 0.5) / 32
        d = peak * lens(a[..., None] + (x - a)[..., None] * u, z[:, None] * u)
        return np.hypot(x - a, z) * (1000 / (CAND[:, None, None, None] + d)).mean(-1)

    t = delays(TX)[:, :, None] + delays(RX)[:, None]
    A = np.exp(
        -2j * np.pi * BANDS[:, None, None] * t.reshape(len(CAND), 1, 32, 51)
    ) / np.sqrt(51)
    return A @ A.conj().swapaxes(-2, -1)


def marginal_curve(K, y):
    # Equal weight on signal fractions 1%, 5%, 20%. Uniform speed grid.
    from scipy.special import logsumexp

    z = y.reshape(3, 32)
    z = z / np.sqrt((abs(z) ** 2).mean(-1, keepdims=True))
    d, V = np.linalg.eigh(K)
    power = abs((V.conj().swapaxes(-1, -2) @ z[..., None])[..., 0]) ** 2
    v = 1 + np.array([0.01, 0.05, 0.20]) * (d[..., None] - 1)
    return logsumexp(-(np.log(v) + power[..., None] / v).sum((1, 2)), axis=-1) - np.log(
        3.0
    )


def audit(solver, seed, c, peak, h=0.1):
    y, d = solve_fields(solver, h, seed, c, peak)
    pred = predict(h, seed, peak)
    K = phase_covariance(peak)
    rows = []
    for level, u in zip(LEVELS, y):
        curve = discrepancy(pred, u)
        ll = marginal_curve(K, u)
        rows.append(
            dict(
                level=float(level),
                linear=float(np.linalg.norm(u - level * d) / np.linalg.norm(u)),
                ray=float(curve[CAND == c][0]),
                tangent=float(discrepancy(pred[CAND == c][0], d)),
                estimate=float(CAND[curve.argmin()]),
                curve=curve.tolist(),
                marginal=float(CAND[ll.argmax()]),
                logp=ll.tolist(),
            )
        )
    return dict(seed=seed, c=c, peak=peak, h=h, rows=rows)


def run():
    with tempfile.TemporaryDirectory() as folder:
        solver = compile_solver(folder)
        rows = []
        for seed in [54, 55, 56]:
            for c in [1500, 1540, 1580]:
                for peak in [0, 100]:
                    r = audit(solver, seed, c, peak)
                    rows.append(r)
                    print(
                        seed,
                        c,
                        peak,
                        [(x["linear"], x["ray"], x["estimate"]) for x in r["rows"]],
                        flush=True,
                    )
        fine = [audit(solver, 54, 1540, p, 0.05) for p in (0, 100)]
    out = dict(candidates=CAND.tolist(), rows=rows, fine=fine)
    (OUT / "independent_wave.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    x, z, q = maps(0.1, 54)
    a = ax[0]
    a.imshow(q, extent=(-10, 10, 14, -6), vmin=-1, vmax=1, cmap="RdBu_r")
    a.contour(x, z, lens(x, z), levels=[0.2, 0.6], colors="#098477")
    a.scatter(TX, np.zeros(4), marker="v", color="#374963")
    a.set(
        xlim=(-5, 5),
        ylim=(9, -1),
        xlabel="Lateral (mm)",
        ylabel="Depth (mm)",
        title="Reflectors and lens contours",
    )
    for j, (key, label, color) in enumerate(
        [("linear", "Grid tangent", "#087b6b"), ("ray", "Straight paths", "#bc6832")]
    ):
        a = ax[1]
        groups = [
            [r["rows"][k][key] for r in out["rows"] if r["peak"] == p]
            for p in [0, 100]
            for k in [0, 1]
        ]
        a.bar(
            np.arange(4) + (j - 0.5) * 0.37,
            np.mean(groups, 1),
            yerr=np.std(groups, 1),
            width=0.36,
            color=color,
            label=label,
        )
    ax[1].set(
        xticks=range(4),
        xticklabels=["2%", "15%", "2%", "15%"],
        xlabel="Uniform                  Lens",
        title="Relative field error",
    )
    ax[1].set_ylim(0, 0.245)
    ax[1].legend(frameon=False, fontsize=8)
    for r in out["rows"]:
        if r["seed"] == 54 and r["c"] == 1540:
            for j, row in enumerate(r["rows"]):
                ax[2].plot(
                    CAND,
                    row["curve"],
                    ls=["-", "--"][j],
                    color=["#42649e", "#bc6832"][int(r["peak"] > 0)],
                    label=("Lens" if r["peak"] else "Uniform") + f" {row['level']:.0%}",
                )
    ax[2].axvline(1540, ls=":", color=".2")
    ax[2].set(xlabel="Background speed (m/s)", title="Profiled field mismatch")
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "independent_wave.png", dpi=165)


if __name__ == "__main__":
    run()
