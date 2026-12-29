"""Covariance sensitivity of local scores and a reciprocal RF timing experiment."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.linalg import eigvalsh
import matplotlib.pyplot as plt
from joint_fisher import tangent, information, eliminate, simulate, PHANTOMS, OUT
from channel_response import BANDS

# Stanford RF uses five times the simulator's frequencies. Delays below in ns.
FREQ = 5 * BANDS
OMEGA = 2 * np.pi * FREQ / 1000
TRAIN = np.arange(0, len(FREQ), 2)
TEST = TRAIN + 1


def stress(c, j, d, alpha):
    # Compare optimal scores to source scores, centered under the perturbed law.
    p = len(j) - len(d)
    m = len(d)
    true = (1 - alpha) * c + alpha * np.eye(len(c)) * np.trace(c) / len(c)
    dt = (1 - alpha) * d
    F = information(true, j, dt)[1]
    # Source linear and quadratic statistics. Their sensitivities are the
    # derivatives of their expectations, holding the statistics fixed.
    P = np.linalg.inv(c)
    H = P @ d @ P
    A = j @ P
    S = A @ j.T
    S[p:, p:] += 0.5 * H.reshape(m, -1) @ dt.reshape(m, -1).T
    V = A @ true @ A.T
    h = H @ true
    V[p:, p:] += 0.5 * h.reshape(m, -1) @ h.transpose(0, 2, 1).reshape(m, -1).T
    G = S.T @ np.linalg.solve(V, S)
    eff = eliminate(F, p, m)
    actual = eliminate(G, p, m)
    return dict(
        alpha=alpha,
        retained=eigvalsh(eff, F[:p, :p]).tolist(),
        efficiency=eigvalsh(actual, eff).tolist(),
        relative=eigvalsh(eff, j[:p] @ P @ j[:p].T).tolist(),
    )


def reciprocal(key):
    from native_data import h5py, Cache

    with h5py.File(Cache(key)) as f:
        t = f["tracks/track_2"]
        s = t["scan"]
        fs = float(s["sampling_frequency"][()])
        origin = s["initial_times"][:]
        assert np.allclose(origin, origin[0])
        assert np.allclose(s["transmit_origins"][:, 0], f["probe/probe_geometry"][:, 0])
        raw = t["data/raw_data"][0, :, :, :, 0]
    n = len(raw)
    i, j = np.where(np.triu(np.ones((n, n)), 1))
    take = j - i <= 24
    i, j = i[take], j[take]
    a = np.concatenate([i, j])
    b = np.concatenate([j, i])
    time = (np.arange(raw.shape[1]) / fs + origin[0]) * 1e6
    waves = []
    for depth in (10, 15, 20, 25):
        delta = time - 2 * depth / 1.54
        subset = np.abs(delta) < 2
        u = delta[subset]
        win = 0.5 + 0.5 * np.cos(np.pi * u / 2)
        basis = win[:, None] * np.exp(-2j * np.pi * u[:, None] * FREQ)
        waves.append(raw[a[:, None], np.where(subset)[0], b[:, None]] @ basis)
    x, y = np.split(np.stack(waves), 2, axis=1)
    # Normalize each depth and frequency by average pair energy.
    scale = ((abs(x) ** 2 + abs(y) ** 2) / 2).mean(1, keepdims=True)
    return i, j, x / np.sqrt(scale), y / np.sqrt(scale)


def fit(i, j, u, kind):
    # u contains normalized complex cross-products of reciprocal measurements.
    n = int(j.max() + 1)
    omega = OMEGA[TRAIN]
    if kind == "Zero":
        return np.zeros((2, n))
    design = {
        "Phase": np.ones((len(TRAIN), 1)),
        "Delay": -omega[:, None],
        "Both": np.column_stack([np.ones(len(TRAIN)), -omega]),
    }[kind]
    # Weighted fit of principal phase differences with one gauge per bank.
    c = u[:, TRAIN]
    weights = abs(c)
    target = weights * np.angle(c)
    B = np.eye(n)[i] - np.eye(n)[j]
    A = np.block(
        [[B.T @ ((weights @ (d * e))[:, None] * B) for e in design.T] for d in design.T]
    )
    b = (B.T @ target @ design).T.ravel()
    param = np.linalg.solve(
        A + np.kron(np.eye(design.shape[1]), np.ones((n, n)) / n), b
    ).reshape(-1, n)
    out = np.zeros((2, n))
    if kind == "Both":
        return param
    out[int(kind == "Delay")] = param[0]
    return out


def factors(param, i, j):
    a, d = param[:, i] - param[:, j]
    return np.exp(1j * (a[:, None] - d[:, None] * OMEGA))


def measure(bank):
    rows = []
    rng = np.random.default_rng(705)
    for key, (i, j, x, y) in bank.items():
        cross = np.mean(
            [
                np.mean(a * b.conj(), axis=0)
                for k, (_, _, a, b) in bank.items()
                if k != key
            ],
            axis=0,
        )
        fits = {
            kind: fit(i, j, cross, kind) for kind in ["Zero", "Phase", "Delay", "Both"]
        }

        def error(param):
            e = x - y * factors(param, i, j)
            return (abs(e[:, :, TEST]) ** 2).mean(1)

        scores = {k: error(q).tolist() for k, q in fits.items()}
        # Internal replication across disjoint depth gates, same device/file.
        local = {}
        for kind in fits:
            hold = []
            for train, test in [([0, 2], [1, 3]), ([1, 3], [0, 2])]:
                product = np.mean(x[train] * y[train].conj(), axis=0)
                hold.extend(error(fit(i, j, product, kind))[test].tolist())
            local[kind] = hold
        print("within", key, {k: np.mean(v) for k, v in local.items()})
        # Paired injection into training cross spectra. Refit and subtract
        # pre-injection fit to avoid treating native delays as ground truth.
        recovery = []
        for _ in range(20):
            dt = rng.normal(size=j.max() + 1)
            dt = 5 * (dt - dt.mean()) / dt.std()
            f = factors(np.stack([np.zeros_like(dt), dt]), i, j)
            est = fit(i, j, cross * f, "Delay")[1] - fits["Delay"][1]
            recovery.append(float(np.sqrt(((est - dt) ** 2).mean())))
        print(
            key,
            {k: np.mean(v) for k, v in scores.items()},
            "sd",
            fits["Delay"][1].std(),
            "injection",
            np.mean(recovery),
            flush=True,
        )
        rows.append(
            dict(
                key=key,
                pairs=len(i),
                scores=scores,
                local=local,
                delay=fits["Delay"][1].tolist(),
                joint=fits["Both"].tolist(),
                injection=recovery,
            )
        )
    return rows


def run(root):
    f, _ = simulate(root)
    t = tangent(f.model())
    sweep = []
    for a in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]:
        result = stress(*t, a)
        print(
            a,
            [
                (np.min(result[k]), np.mean(result[k]))
                for k in ["retained", "efficiency", "relative"]
            ],
            flush=True,
        )
        sweep.append(result)
    rows = measure({k: reciprocal(k) for k in PHANTOMS})
    print("delay agreement", np.corrcoef([r["delay"] for r in rows]))
    (OUT / "timing_robustness.json").write_text(
        json.dumps(dict(sweep=sweep, folds=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for k, color, title in zip(
        ["retained", "efficiency"],
        ["#516788", "#007964"],
        ["After eliminating delays", "Source score efficiency"],
    ):
        for op, style in [(np.mean, "-"), (np.min, "--")]:
            ax[0].plot(
                [r["alpha"] * 100 for r in sweep],
                [op(r[k]) * 100 for r in sweep],
                "o" + style,
                color=color,
                ms=3,
                label=title if style == "-" else None,
            )
    ax[0].set(
        title="Mean and minimum (dashed)",
        xlabel="Isotropic replacement (%)",
        ylabel="Information (%)",
    )
    ax[0].legend(frameon=False, fontsize=8)
    for l, (r, c) in enumerate(zip(rows, ["#516788", "#b16c37", "#007964"])):
        ax[1].plot(
            np.arange(len(r["delay"])) + 1, r["delay"], color=c, label=r["key"], lw=0.95
        )
        m = [np.mean(v) for v in r["scores"].values()]
        ax[2].bar(
            np.arange(3) + 0.22 * (l - 1),
            100 * (1 - np.array(m[1:]) / m[0]),
            0.21,
            color=c,
        )
    ax[1].set(
        title="Fitted Tx minus Rx delay",
        xlabel="Element index",
        ylabel="Relative delay (ns)",
    )
    ax[1].legend(frameon=False, ncol=3, fontsize=8)
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(
        xticks=range(3),
        xticklabels=["Phase", "Delay", "Both"],
        title="Held-out RF error reduction",
        ylabel="Improvement over zero (%)",
    )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "timing_robustness.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
