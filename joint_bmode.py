"""Joint reflectivity and speed inference with a noisy disjoint-aperture B-mode."""

import json, tempfile
import numpy as np
import matplotlib.pyplot as plt
from wave_prior import (
    C,
    PEAK,
    H,
    ROI,
    LEVELS,
    OUT,
    compile_solver,
    solve_fields,
    maps,
    basis,
)


def fields(start=0, end=80):
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)
        out = []
        for i in range(start, end):
            y, _ = solve_fields(solver, H, 5500 + i, C[i % 5], PEAK)
            out.append(y)
            print(i, flush=True)
    return np.stack(out)


from scipy.special import softmax
from scipy.linalg import cho_solve
from wave_prior import fit_kernel, smooth, real

TRAIN = 60
MAIN = [0, 2]
AUX = [1, 3]


def fit_bmode(db, q, bins=8):
    # Estimate local variance from pooled pixels on training maps only.
    edges = np.quantile(db, np.arange(1, bins) / bins)
    k = np.digitize(db, edges)
    return np.array(
        [
            [db[k == j].mean(), db[k == j].var(), (q[k == j] ** 2).mean()]
            for j in range(bins)
        ]
    )


def variance(db, table, sigma):
    # Equal-frequency mixture for clean brightness with additive Gaussian dB noise.
    mu, v, power = table.T
    v = v + sigma**2 + 1.0e-6
    weights = softmax(-0.5 * ((db[..., None] - mu) ** 2 / v + np.log(v)), -1)
    return weights @ power


def split(op, y, shots):
    return op[:, :, shots].reshape(len(C), 3, -1, op.shape[-1]), y[:, :, shots].reshape(
        len(y), 3, -1
    )


def bmode(op, y):
    # Coherently backproject the auxiliary bands at a fixed 1540 m/s.
    a = op[2].reshape(-1, op.shape[-1])
    mag = abs(y.reshape(len(y), -1) @ a.conj()) / np.sqrt((abs(a) ** 2).sum(0))
    return 20 * np.log10(mag.clip(1.0e-10))


def infer(B, y, var):
    # q = L diag(sqrt(var)) z, z white real Gaussian. B = G L.
    # Return posterior mean conditional on each speed, in innovation space.
    cov = (B * var) @ B.T + np.eye(len(B))
    L = np.linalg.cholesky(cov)
    a = cho_solve((L, True), y)
    return -0.5 * (a @ y) - np.log(L.diagonal()).sum(), var * (B.T @ a)


def estimate(G, Y, variances, width):
    B = smooth(G, width, 1.0)
    means = []
    p = []
    for y, v in zip(Y, variances):
        ll, m = zip(*[infer(b, y, v) for b in B])
        w = softmax(ll)
        p.append(w)
        means.append(smooth(w @ np.stack(m), width, 1.0))
    return np.array(p), np.array(means)


def metrics(p, m, q, i):
    v = p @ C
    return dict(
        mae=abs(v - C[i]).tolist(),
        bits=np.log2((p[np.arange(len(p)), i] * len(C)).clip(1.0e-300)).tolist(),
        relative=(np.linalg.norm(m - q, axis=1) / np.linalg.norm(q, axis=1)).tolist(),
        speed=v.tolist(),
        prob=p.tolist(),
    )


def run(fields):
    Q = np.array([maps(H, 5500 + i)[2][ROI] for i in range(len(fields))])
    q = Q.reshape(len(Q), -1)
    width = fit_kernel(Q[:TRAIN])
    op = basis().reshape(len(C), 3, 4, 8, -1)
    idx = np.arange(len(Q)) % len(C)
    fit = np.stack(
        [op[i].reshape(3, 32, -1) @ v for i, v in zip(idx[:TRAIN], q[:TRAIN])]
    )
    rows = []
    for j, lev in enumerate(LEVELS):
        obs = fields[:, j].reshape(-1, 3, 32)
        gain = (fit.conj() * obs[:TRAIN]).sum((0, 2)) / (abs(fit) ** 2).sum((0, 2))
        residual = obs[:TRAIN] - gain[:, None] * fit
        noise = np.sqrt(np.mean(abs(residual) ** 2, axis=(0, 2)) / 2)
        A = op * (gain / noise)[None, :, None, None, None]
        Y = fields[:, j] / noise[:, None, None]
        db = bmode(*split(A, Y, AUX))
        table = fit_bmode(db[:TRAIN], q[:TRAIN])
        noisy = (
            db[TRAIN:]
            + np.random.default_rng(560 + j).normal(size=db[TRAIN:].shape) * 6
        )
        base = np.full_like(noisy, np.mean(q[:TRAIN] ** 2))
        aux = variance(noisy, table, 6)
        row = dict(level=float(lev), table=table.tolist(), methods={})
        for name, v in [
            ("RF", base),
            ("Clean B", variance(db[TRAIN:], table, 0)),
            ("Naive", variance(noisy, table, 0)),
            ("Uncertain", aux),
            ("Shuffled", aux),
            ("All RF", base),
        ]:
            a, y = split(A, Y, list(range(4)) if name == "All RF" else MAIN)
            G = np.concatenate(
                [
                    a.real.reshape(len(C), -1, q.shape[1]),
                    a.imag.reshape(len(C), -1, q.shape[1]),
                ],
                1,
            )
            if name == "Shuffled":
                # Exhaust all 19 wrong pairings for each held-out map.
                ids = np.tile(np.arange(len(v)), len(v) - 1)
                v = np.concatenate([np.roll(v, k, axis=0) for k in range(1, len(v))])
            else:
                ids = np.arange(len(v))
            p, m = estimate(G, real(y[TRAIN:])[ids], v, width)
            r = metrics(p, m, q[TRAIN:][ids], idx[TRAIN:][ids])
            row["methods"][name] = r
            print(
                lev,
                name,
                *[np.mean(r[k]) for k in ["mae", "bits", "relative"]],
                flush=True,
            )
        rows.append(row)
    result = dict(width=float(width), rows=rows)
    (OUT / "joint_bmode.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for a, key, title in zip(
        ax,
        ["mae", "bits", "relative"],
        ["Speed MAE (m/s)", "Log gain (bits)", "Relative map error"],
    ):
        for j, r in enumerate(out["rows"]):
            vals = [np.mean(v[key]) for v in r["methods"].values()]
            a.bar(
                np.arange(6) + 0.36 * (j - 0.5),
                vals,
                0.35,
                color=["#47659b", "#007a68"][j],
                label=f"{r['level']:.0%} contrast",
            )
        a.set(xticks=range(6), title=title)
        a.set_xticklabels(list(r["methods"]), rotation=30, ha="right")
        a.spines[["top", "right"]].set_visible(False)
        a.axhline(0, color=".3", lw=0.8)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(OUT / "joint_bmode.png", dpi=165)


if __name__ == "__main__":
    run(fields())
