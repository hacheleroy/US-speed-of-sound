"""Profile inter-band correlation after Gaussian integration of reflectivity."""

import json, sys
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from cross_band import adj, collect, OUT

RHO = [0.0, 0.25, 0.5, 0.75, 1.0]
NOISE = [0.01, 0.12, 1.0, 10.0, 100.0]
LABELS = [
    "independent",
    "shared",
    "selected",
    "selected_delay",
    "fixed",
    "fixed_delay",
    "fixed_independent_delay",
    "fixed_shared_delay",
]


def covariance(a, b, r):
    n, f, _, _, d = a.shape
    x = a.reshape(n, f, -1, d)
    z = b.reshape(n, f, -1, d)
    Q = r + (1 - r) * np.eye(f)
    return (x.reshape(n, -1, d) @ adj(z.reshape(n, -1, d))) * np.repeat(
        np.repeat(Q, x.shape[2], axis=0), z.shape[2], axis=1
    )


def objective(params, y, inv, w):
    # Profile a nuisance power per tile. The diagonal phase transform
    # is unitary so neither determinant nor eigenvalues depend on it.
    n, f, r, k = y.shape
    delay = params.reshape(n, r)
    delay = delay - delay.mean(1, keepdims=True)
    phase = w[None, :, None, None] * delay[:, None, :, None]
    u = y * np.exp(1j * phase)
    z = (inv @ u.reshape(n, -1, 1)).reshape(y.shape)
    e = (u.conj() * z).real.sum((1, 2, 3)).clip(1e-24)
    m = f * r * k
    loss = m * np.log(e / m).sum() + 0.5 * np.sum((delay / 25.0) ** 2)
    g = (
        2 * m * (w[None, :, None, None] * (u.conj() * z).imag).sum((1, 3)) / e[:, None]
        + delay / 25**2
    )
    return loss, (g - g.mean(1, keepdims=True)).ravel()


def estimate(A, Y, f):
    # Only training measurements enter here. Use per-file amplitude
    # normalization from the observed bands. Fix instrumental phases to zero.
    a, b = A[:, :, :, :2], A[:, :, :, 2:]
    n = len(a)
    m = Y[0].size
    scale = np.sqrt(np.mean(abs(Y) ** 2, (0, 2, 3), keepdims=True)).clip(1e-15)
    y = Y / scale
    w = 2 * np.pi * f * 1e-9
    table = []
    for r in RHO:
        K = covariance(a, a, r)
        lam, U = np.linalg.eigh(K)
        e = abs((adj(U) @ y.reshape(n, m, 1))[..., 0]) ** 2
        for noise in NOISE:
            d = lam + noise
            score = (
                np.log(d).sum(1) + m * np.log((e / d).sum(1).clip(1e-24) / m)
            ).mean()
            table.append((score, r, noise))

    def predict(row, delay):
        score, r, noise = row
        inv = np.linalg.inv(covariance(a, a, r) + noise * np.eye(m))
        t = np.zeros((n, a.shape[2]))
        if delay:
            fit = minimize(
                objective,
                t.ravel(),
                args=(y, inv, w),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=120),
            )
            if not fit.success:
                raise RuntimeError(fit.message)
            t = fit.x.reshape(t.shape)
            t -= t.mean(1, keepdims=True)
        D = np.exp(-1j * w[None, :, None, None] * t[:, None, :, None])
        z = inv @ (D.conj() * y).reshape(n, m, 1)
        p = D * scale * (covariance(b, a, r) @ z).reshape(n, 3, 8, 2)
        return p, t, dict(rho=r, noise=noise, score=score)

    best = min(table)
    fixed = min(x for x in table if x[2] == 0.12)
    return [predict(min(x for x in table if x[1] == r), False) for r in (0, 1)] + [
        predict(best, False),
        predict(best, True),
        predict(fixed, False),
        predict(fixed, True),
        *[
            predict(min(x for x in table if x[2] == 0.12 and x[1] == r), True)
            for r in (0, 1)
        ],
    ]


def score(A, Y, f, truth):
    result = {}
    for name, (pred, t, record) in zip(LABELS, estimate(A, Y[:, :, :, :2], f)):
        test = Y[:, :, :, 2:]

        def power(x):
            return (abs(x) ** 2).sum((1, 2, 3))

        record.update(
            power_ratio=power(pred).sum() / power(test).sum(),
            nmse=np.mean(power(pred - test) / power(test).clip(1e-24)),
            rms_ns=np.mean(t * t) ** 0.5,
        )
        if truth is not None:
            record.update(rmse_ns=np.mean((truth - t) ** 2) ** 0.5)
        result[name] = record
    return result


def synthetic(A, f, seed, r, delay):
    g = np.random.default_rng(seed)

    def cn(shape):
        return (g.normal(size=shape) + 1j * g.normal(size=shape)) / np.sqrt(2)

    n = len(A)
    v = np.sqrt(r) * cn((n, 1, 9)) + np.sqrt(1 - r) * cn((n, 3, 9))
    u = np.einsum("nfijk,nfk->nfij", A, v)
    t = g.normal(size=(n, 8))
    t -= t.mean(1, keepdims=True)
    t *= delay / np.sqrt(np.mean(t**2))
    z = np.exp(-2j * np.pi * f[None, :, None, None] * 1e-9 * t[:, None, :, None]) * u
    return z + 0.1 * cn(z.shape), t


def main(replay):
    from speckle_rf import DIR, UNC, EXTERNAL, run

    keys = UNC + list(EXTERNAL)
    res = dict(files={}, groups={})
    for i, k in enumerate(keys):
        if replay:
            run(k, collect, "bands", hold_tx=True)
        with np.load(DIR / (k + "bands.npz")) as x:
            A, Y, f = [x[l][:, 0] for l in ["A", "Y", "freq"]]
        assert np.allclose(f, f[0])
        f = f[0]
        row = {"native": score(A, Y, f, None)}
        for label, r, d in [
            ("null_independent", 0, 0),
            ("null_partial", 0.55, 0),
            ("moving_screen", 0.55, 18),
        ]:
            z, t = synthetic(A, f, 5560 + i, r, d)
            row[label] = score(A, z, f, t)
        res["files"][k] = row
        print(k, row["native"]["selected"], flush=True)
    for group, ids in [
        ("UNC", UNC),
        ("Stanford", keys[8:11]),
        ("Waterloo", keys[11:]),
    ] + [(j, keys) for j in ("null_independent", "null_partial", "moving_screen")]:
        rows = [
            res["files"][k][
                "native" if group in ("Stanford", "Waterloo", "UNC") else group
            ]
            for k in ids
        ]
        stats = {
            l: {m: float(np.mean([x[l][m] for x in rows])) for m in rows[0][l]}
            for l in LABELS
        }
        stats["rho"] = [x["selected"]["rho"] for x in rows]
        stats["wins"] = sum(
            bool(x["selected_delay"]["nmse"] < x["selected"]["nmse"]) for x in rows
        )
        res["groups"][group] = stats
        print(group, stats, flush=True)
    (OUT / "marginal_bands.json").write_text(json.dumps(res, allow_nan=False, indent=2))
    plot(res)


def plot(res):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    groups = list(res["groups"].values())
    colors = ["#355372", "#c1763b", "#008273", "#784f84"]
    for i, (l, c) in enumerate(zip(LABELS, colors)):
        for j in (0, 1):
            if j:
                l = LABELS[2 + i]
            values = [a[l]["nmse"] for a in (groups[3:] if j == 0 else groups[:3])]
            ax[j].bar(
                np.arange(3) + 0.2 * (i - 1.5),
                values,
                0.19,
                color=c,
                label=(
                    ["Independent", "Shared", "Selected", "Selected + delay"]
                    if not j
                    else [
                        "Fitted noise",
                        "Fitted + delay",
                        "Fixed noise",
                        "Fixed + delay",
                    ]
                )[i],
            )
    ax[0].set(
        xticks=range(3),
        xticklabels=["Indep.", "Partial", "Partial + delay"],
        yscale="log",
        ylabel="Test NMSE",
    )
    ax[0].legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
    )
    ax[1].set(
        xticks=range(3), xticklabels=["UNC", "Stanford", "Waterloo"], ylabel="Test NMSE"
    )
    ax[1].legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
    )
    ax[1].axhline(1, lw=1, color="k")
    for i, g in enumerate(groups[:3]):
        ax[2].scatter(
            np.arange(len(g["rho"])) + sum(len(v["rho"]) for v in groups[:i]),
            g["rho"],
            color=colors[i],
            label=["UNC", "Stanford", "Waterloo"][i],
        )
    ax[2].set(yticks=RHO, ylabel="Selected correlation", xlabel="File index")
    ax[2].legend(frameon=False, fontsize=8)
    for a, title in zip(
        ax, ["A   Controlled signals", "B   Native RF", "C   Two training transmits"]
    ):
        a.spines[["right", "top"]].set_visible(False)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "marginal_bands.png", dpi=165)


if __name__ == "__main__":
    main("--cached" not in sys.argv)
