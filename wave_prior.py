"""Speed evidence from full-wave data with progressively constrained reflectivity."""

import tempfile, json
import numpy as np
from scipy.special import hankel2, logsumexp
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from independent_wave import (
    maps,
    lens,
    compile_solver,
    solve_fields,
    TX,
    RX,
    BANDS,
    LEVELS,
    OUT,
)

C = np.arange(1500, 1581, 20)
PEAK = 100
H = 0.1
ROI = np.s_[104:147, 64:137]


def simulate():
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)
        fields = []
        for i in range(40):
            y, _ = solve_fields(solver, H, 5500 + i, C[i % 5], PEAK)
            fields.append(y)
            print(i, flush=True)
    return np.stack(fields)


def basis():
    # An independent straight-path Born operator on a cropped 0.1 mm grid.
    x, z, _ = maps(H, 5500)
    x, z = x[ROI].ravel(), z[ROI].ravel()

    def green(a, c):
        length = np.hypot(x - a[:, None], z)
        u = (np.arange(32) + 0.5) / 32
        l = lens(a[:, None, None] + (x - a[:, None])[..., None] * u, z[:, None] * u)
        tau = length * (1000 / (c + PEAK * l)).mean(-1)
        return hankel2(0, 2 * np.pi * BANDS[:, None, None] * tau)

    return np.stack(
        [
            (
                green(TX, c)[:, :, None]
                * green(RX, c)[:, None, :]
                * (1000 / (c + PEAK * lens(x, z))) ** 2
            ).reshape(3, 32, -1)
            for c in C
        ]
    )


def fit_kernel(q):
    # Gaussian random field obtained by smoothing independent real innovations.
    # Ratio of lag-one covariance to variance estimates exp[-h^2/(4 sigma^2)].
    r = (np.mean(q[:, :, 1:] * q[:, :, :-1]) + np.mean(q[:, 1:] * q[:, :-1])) / (
        2 * np.mean(q * q)
    )
    return H / np.sqrt(-4 * np.log(np.clip(r, 0.05, 0.99)))


def smooth(A, width, scale):
    shape = (43, 73)
    arr = A.reshape(-1, *shape)
    if width == 0:
        return A * scale
    sig = width / H
    k = gaussian_filter(np.eye(1, 73, 36)[0], sig, mode="constant")
    return (
        gaussian_filter(arr, (0, sig, sig), mode="constant") * (scale / (k @ k))
    ).reshape(A.shape)


def measurements(m):
    if not m:
        return np.zeros((0, 43 * 73))
    zz, xx = np.indices((43, 73))
    labels = zz * m // 43 * 2 * m + xx * 2 * m // 73
    M = np.eye(2 * m * m)[labels.ravel()].T
    return M / M.sum(1, keepdims=True)


def condition(B, M):
    # B maps white noise to field, M maps it to the revealed block averages.
    S = B @ B.T
    if len(M) == 0:
        return S, np.zeros((len(B), 0))
    K = np.linalg.solve(M @ M.T, M @ B.T).T
    V = S - (K @ M) @ B.T
    return (V + V.T) / 2, K


def scores(Y, models, X):
    values = []
    for cov, K in models:
        L = np.linalg.cholesky(cov + np.eye(len(cov)))
        r = np.linalg.solve(L, (Y - X @ K.T).T)
        values.append(-0.5 * (r * r).sum(0) - np.log(L.diagonal()).sum())
    return np.stack(values, 1)


def measure(ll, true):
    logp = ll - logsumexp(ll, axis=1, keepdims=True)
    bits = (np.log(len(C)) + logp[np.arange(len(ll)), true]) / np.log(2)
    est = np.exp(logp) @ C
    return dict(
        bits=bits.tolist(),
        mae=np.abs(est - C[true]).tolist(),
        pred=est.tolist(),
        logp=logp.tolist(),
    )


def real(x):
    z = x.reshape(len(x), -1)
    return np.concatenate([z.real, z.imag], 1)


def run(y):
    Q = np.array([maps(H, 5500 + i)[2][ROI] for i in range(len(y))])
    width = fit_kernel(Q[:20])
    std = Q[:20].std()
    A = basis()
    q = Q.reshape(len(y), -1)
    idx = np.arange(len(y)) % len(C)
    fit = np.stack([A[k] @ v for k, v in zip(idx[:20], q[:20])])
    out = dict(width_mm=float(width), std=float(std), rows=[])
    for j, lev in enumerate(LEVELS):
        obs = y[:, j].reshape(-1, 3, 32)
        gain = (fit.conj() * obs[:20]).sum((0, 2)) / (abs(fit) ** 2).sum((0, 2))
        residual = obs[:20] - gain[:, None] * fit
        noise = np.sqrt(np.mean(abs(residual) ** 2, axis=(0, 2)) / 2)
        op = A * (gain / noise)[None, :, None, None]
        G = np.concatenate(
            [op.real.reshape(len(C), 96, -1), op.imag.reshape(len(C), 96, -1)], 1
        )
        Y = real(obs[20:] / noise[:, None])
        target = idx[20:]
        row = dict(
            level=float(lev),
            sigma=noise.tolist(),
            gain=np.stack([gain.real, gain.imag], 1).tolist(),
            methods={},
        )
        for w, tag in [(0, "White"), (width, "Learned")]:
            B = smooth(G, w, std)
            for m in [0, 2, 4, 5, 6, 7, 8]:
                M = measurements(m)
                R = smooth(M, w, std) if m else M
                ll = scores(Y, [condition(b, R) for b in B], q[20:] @ M.T)
                row["methods"][tag if not m else tag + " " + str(len(M))] = measure(
                    ll, target
                )
        ll = np.stack([-0.5 * ((Y - q[20:] @ g.T) ** 2).sum(1) for g in G], 1)
        row["methods"]["Known"] = measure(ll, target)
        out["rows"].append(row)
        for k, r in row["methods"].items():
            print(lev, k, np.mean(r["bits"]), np.mean(r["mae"]), flush=True)
    print(width, std)
    (OUT / "wave_prior.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True)
    for i, (key, title) in enumerate(
        [("bits", "Log score gain (bits)"), ("mae", "Speed MAE (m/s)")]
    ):
        for j, r in enumerate(out["rows"]):
            a = ax[i, j]
            for tag, color in [("White", "#47659b"), ("Learned", "#007a68")]:
                vals = [
                    np.mean(v[key])
                    for k, v in r["methods"].items()
                    if k.startswith(tag)
                ]
                a.plot(vals, marker="o", label=tag, color=color)
            a.scatter(
                7,
                np.mean(r["methods"]["Known"][key]),
                marker="D",
                label="Known map",
                color="#ce6b2e",
            )
            a.axhline(
                0 if i == 0 else 24,
                color=".25",
                ls="--",
                lw=1,
                label="Uniform speed prior",
            )
            if i == 0:
                a.set_title(f"{r['level']:.0%} contrast")
            if i == 1:
                a.set_xlabel("Revealed block means")
            a.set(
                xticks=range(8),
                xticklabels=["0", "8", "32", "50", "72", "98", "128", "Full"],
                ylabel=title,
            )
            a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "wave_prior.png", dpi=165)


if __name__ == "__main__":
    run(simulate())
