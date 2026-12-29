"""Learn RF precision by maximizing worst-environment speed score efficiency."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from joint_fisher import (
    design,
    derivative,
    tangent,
    information,
    eliminate,
    simulate,
    PHANTOMS,
    OUT,
)
from speed_likelihood import pack, D, generate, fields, noisy, rotate, native, Density


def change(c, omega):
    a = np.stack([derivative(c, w) for w in omega])
    return a + a.transpose(0, 2, 1)


def moments(bank, j, omega, c):
    """Sensitivity and cross-covariance of the basis scores under law c."""
    k = len(bank)
    m = len(omega)
    p = len(j) - m
    d = change(c, omega)
    F = information(c, j, d)[1]
    reference = eliminate(F, p, m)
    A = j @ bank
    S = A @ j.T
    # When timing rotates the covariance it rotates the precision as well.
    H = -np.stack([change(P, omega) for P in bank])
    S[:, p:, p:] += 0.5 * (H.reshape(k, m, -1) @ d.reshape(m, -1).T)
    V = (A.reshape(-1, len(c)) @ c @ A.reshape(-1, len(c)).T).reshape(
        k, len(j), k, len(j)
    )
    h = H.reshape(k * m, len(c), len(c)) @ c
    V[:, p:, :, p:] += 0.5 * (
        h.reshape(k * m, -1) @ h.transpose(0, 2, 1).reshape(k * m, -1).T
    ).reshape(k, m, k, m)
    return S, V, reference


def efficiency(weights, stats):
    S, V, f = stats
    a = np.einsum("k,kij->ij", weights, S)
    b = np.einsum("k,l,kilj->ij", weights, weights, V)
    g = a.T @ np.linalg.solve(b, a)
    return eigvalsh(eliminate(g, len(f), len(g) - len(f)), f)


def optimize(train):
    k = len(train[0][0])

    def bounds(x):
        return np.array([efficiency(x[:-1], s).mean() - x[-1] for s in train])

    best = None
    for start in [np.ones(k) / k, *np.eye(k)]:
        sol = minimize(
            lambda x: -x[-1],
            np.r_[start, 0.0],
            method="SLSQP",
            constraints=[
                dict(type="eq", fun=lambda x: x[:-1].sum() - 1),
                dict(type="ineq", fun=bounds),
            ],
            bounds=[(0.0, 1.0)] * (k + 1),
            options=dict(ftol=1.0e-9, maxiter=180),
        )
        if sol.success and (best is None or sol.fun < best.fun):
            best = sol
    if best is None:
        raise RuntimeError("No feasible fit")
    return best.x[:-1]


def complete(base, c):
    # Replace the observed residual block and retain hidden | observed, speed.
    gain = base.lik.precision @ base.c[:D, D:]
    residual = base.c[D:, D:] - base.c[D:, :D] @ gain
    full = np.block([[c, c @ gain], [gain.T @ c, residual + gain.T @ c @ gain]])
    return Density(base.m, base.b, 0.5 * (full + full.T))


def run(root):
    f, (test, q, dt) = simulate(root)
    base = f.model()
    c, j, _ = tangent(base)

    def scale(u):
        return u * (np.trace(c) / np.trace(u))

    def empirical(x):
        a = x - x.mean(0)
        return scale(a.T @ a)

    # Independent calibration maps 128..159. Two contrasts and four instrument draws.
    raw = generate(root, True)
    wave = np.tile((raw[129:161, 1:] - raw[0, 0]).reshape(-1, 4, 8, 12), (4, 1, 1, 1))
    maps = np.tile(np.repeat(fields()[128:160].reshape(32, -1), 2, 0), (4, 1))
    rng = np.random.default_rng(711)
    delays = rng.uniform(-0.45, 0.45, len(wave))
    x = noisy(wave, delays, rng.uniform(5, 30, len(wave)), 712, True)

    def residual(x, dt, maps):
        return empirical(
            pack(rotate(x, dt))[:, :D] - base.m[:D] - f.encode(maps) @ j[:16]
        )

    cal = residual(x, delays, maps)
    white = scale(np.eye(D))
    # Keep frequency and quadrature correlations within each trace.
    channel = np.tile(np.arange(D // 2) // 12, 2)
    block = c * (channel[:, None] == channel[None, :])
    train = {
        "Source": c,
        "White25": 0.75 * c + 0.25 * white,
        "Trace50": 0.5 * (c + block),
        "Calibration": 0.5 * (c + cal),
    }
    bank = np.linalg.inv(np.array(list(train.values())))
    omega = design()
    stats = [moments(bank, j, omega, u) for u in train.values()]
    weights = optimize(stats)
    print("weights", weights, flush=True)
    # Secondary fit. Separate the maps used to estimate a covariance from
    # those used to assess efficiency. Both contrasts stay in the same fold.
    halves = []
    for keep in (np.arange(len(x)) % 64 < 32, np.arange(len(x)) % 64 >= 32):
        halves.append(0.5 * (c + residual(x[keep], delays[keep], maps[keep])))
    folds = []
    for a, b in (halves, halves[::-1]):
        basis = bank.copy()
        basis[-1] = np.linalg.inv(a)
        folds.append(moments(basis, j, omega, b))
    cross = optimize(stats[:3] + folds)
    print("cross", cross, flush=True)
    # Normalize overall precision scale by matching mean residual power.
    policies = {
        "Source": np.eye(4)[0],
        "White25": np.eye(4)[1],
        "Equal": np.ones(4) / 4,
        "Robust": weights,
        "Cross-fit": cross,
    }
    models = {
        name: complete(base, scale(np.linalg.inv(np.einsum("k,kij->ij", w, bank))))
        for name, w in policies.items()
    }
    files = {key: native(key) for key in PHANTOMS}
    # These are proxy laws for testing robustness, never input to fitting.
    probe = {"White50": 0.5 * (c + white)}
    for label, sl in [("Single", slice(0, 64)), ("Double", slice(64, None))]:
        probe[label] = 0.5 * (c + residual(test[sl], dt[sl], q[sl]))
    for key, v in files.items():
        probe[key] = 0.5 * (c + empirical(pack(v)[:, :D]))
    envs = {}
    for key, s in zip(train, stats):
        envs[key] = {tag: efficiency(w, s).tolist() for tag, w in policies.items()}
    for key, v in probe.items():
        s = moments(bank, j, omega, v)
        envs[key] = {tag: efficiency(w, s).tolist() for tag, w in policies.items()}
    for key, vals in envs.items():
        print(
            key, {k: round(float(np.mean(v)), 5) for k, v in vals.items()}, flush=True
        )
    rows = {}
    for tag, m in models.items():
        z, _ = m.score(test)
        rms = np.sqrt(((f.decode(z) - q) ** 2).mean(1))
        actual = {
            k: {v: u.tolist() for v, u in m.score(x)[1].items()}
            for k, x in files.items()
        }
        rows[tag] = dict(rmse=rms.tolist(), phantoms=actual)
        print(
            tag,
            rms.mean(),
            rms[:64].mean(),
            rms[64:].mean(),
            *[np.mean([r[n] for r in actual.values()]) for n in ("nll", "nmse")],
            flush=True
        )
    (OUT / "robust_precision.json").write_text(
        json.dumps(
            dict(
                basis=list(train),
                weights=weights.tolist(),
                cross=cross.tolist(),
                held_calibration=[
                    {k: efficiency(w, s).tolist() for k, w in policies.items()}
                    for s in folds
                ],
                spectra=envs,
                scores=rows,
            ),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for l, (tag, col) in enumerate(
        zip(policies, ["#526888", "#b67540", "#9c85aa", "#007964", "#364057"])
    ):
        a = rows[tag]
        eff = [
            100 * min(np.mean(envs[k][tag]) for k in keys)
            for keys in [list(train), list(probe)[:3], PHANTOMS]
        ]
        for b, values, labels, title in zip(
            ax,
            [
                eff,
                [np.mean(a["rmse"][:64]), np.mean(a["rmse"][64:])],
                [np.mean(a["phantoms"][k]["nll"]) for k in PHANTOMS],
            ],
            [["Fit", "Sim.", "RF proxy"], ["Single", "Double"], PHANTOMS],
            ["Worst mean efficiency (%)", "Map RMSE (m/s)", "Masked RF (nats / entry)"],
        ):
            b.bar(
                np.arange(len(labels)) + 0.16 * (l - 2),
                values,
                0.15,
                label=tag,
                color=col,
            )
            b.set(xticks=range(len(labels)), xticklabels=labels, title=title)
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(OUT / "robust_precision.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
