"""Receive delay screens shared across all 24 regions of one acquisition."""

import json
import numpy as np
from scipy.special import i1e, i0e
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from phase_information import tile, estimate, gain, OUT, TREES


def geometry(items, order):
    # Derivatives of rephasing in radians per m/s and per ns.
    g = np.stack([r["g"] for r in items])
    T, F, E = g.shape
    u = np.stack([r["rx"][order] for r in items])
    sensors, index = np.unique(u.reshape(-1, 2), axis=0, return_inverse=True)
    incidence = np.diff(np.eye(len(sensors))[index.reshape(T, E + 1)], axis=1)
    f = np.stack([r["freq"] for r in items])
    omega = 2 * np.pi * f[:, :, None, None] * 1e-9
    A = (g[..., None] * np.eye(T)[:, None, None]).reshape(-1, T)
    D = (omega * incidence[:, None]).reshape(len(A), -1)
    local = (omega * np.eye(T * E).reshape(T, 1, E, -1)).reshape(len(A), -1)
    x = sensors[:, 0] / abs(sensors[:, 0]).max()
    # A common offset has no effect on a phase difference.
    basis = np.polynomial.chebyshev.chebvander(x, 4)[:, 1:]
    basis -= basis.mean(0)
    return A, D, basis, local


def efficiency(A, D, w):
    # Whiten each speed direction before projecting away the delay span.
    a = A * np.sqrt(w[:, None])
    u = a / np.linalg.norm(a, axis=0)
    b = D * np.sqrt(w[:, None])
    res = u - b @ np.linalg.lstsq(b, u, rcond=1e-10)[0]
    eigen = np.linalg.eigvalsh(res.T @ res)
    return dict(
        mean=float(eigen.mean()),
        minimum=float(eigen[0]),
        rank=int((eigen > 1e-8).sum()),
        eigen=eigen.tolist(),
    )


def simulate(A, D, basis, seed):
    # Oracle unwrapped phase increments on the observed acquisition geometry.
    rng = np.random.default_rng(seed)
    R = 128
    c = rng.normal(size=(24, R))
    c *= 25 / np.sqrt((c**2).mean(0))
    coeff = rng.normal(size=(4, R))
    delay = basis @ coeff
    delay *= 10 / np.sqrt((delay**2).mean(0))
    noise = rng.normal(size=(len(A), R)) * 0.10
    results = {}
    for mode, tau in [
        ("Smooth", delay),
        ("Rough", delay + 5 * rng.normal(size=delay.shape)),
    ]:
        y = A @ c + D @ tau + noise
        scores = {}
        for tag, V in [
            ("Ignore", np.empty((len(D.T), 0))),
            ("Smooth", basis),
            ("Channel", np.eye(len(D.T))),
        ]:
            W = np.c_[A, D @ V]
            beta = np.linalg.lstsq(W, y, rcond=1.0e-10)[0]
            residual = V @ beta[24:] - tau
            scores[tag] = dict(
                speed=float(np.sqrt(np.mean((beta[:24] - c) ** 2))),
                delay=float(np.sqrt(np.mean((residual - residual.mean(0)) ** 2))),
            )
        results[mode] = scores
    return results


def native(items, A, S, mu, k, mask=None):
    # Test on the last two emissions. No phase unwrapping of measured fields.
    u = np.stack([r["u"] for r in items]).reshape(-1, 4)
    if mask is None:
        mask = np.ones(len(A), dtype=bool)
    train_k = k * mask
    test_mask = ~mask if not mask.all() else mask
    results = {}
    for tag, W in [
        ("Fixed", np.zeros((len(A), 1))),
        ("Speed", A * 40),
        ("Delay", S * 10),
        ("Joint", np.c_[A * 40, S * 10]),
    ]:

        def objective(b):
            z = u[:, :2] * np.exp(1j * (W @ b - mu))[:, None]
            return 0.5 * b @ b - np.sum(train_k[:, None] * z.real), b + W.T @ (
                train_k * z.imag.sum(1)
            )

        fit = minimize(objective, np.zeros(W.shape[1]), method="L-BFGS-B", jac=True)
        if not fit.success:
            raise RuntimeError(fit.message)
        z = u * np.exp(1j * (W @ fit.x))[:, None]
        values = gain(z, mu[:, None], k[:, None])
        results[tag] = dict(
            train=float(values[mask, :2].mean()),
            test=float(values[test_mask, 2:].mean()),
            coeff=fit.x.tolist(),
        )
    return results


def run():
    from speckle_rf import DIR

    prev = json.loads((OUT / "local_spectrum.json").read_text())
    out = {}
    for family, records in prev["files"].items():
        out[family] = {}
        data = {}
        for key in records:
            with np.load(DIR / (key + "field.npz")) as src:
                data[key] = [
                    {
                        s: src[s][i, 0]
                        for s in ["y", "center", "normal", "depth", "rx", "freq"]
                    }
                    for i in range(24)
                ]
        for label, order in TREES.items():
            cache = {
                key: [dict(**tile(t, order), rx=t["rx"], freq=t["freq"]) for t in items]
                for key, items in data.items()
            }
            out[family][label] = {}
            for j, (key, items) in enumerate(cache.items()):
                A, D, basis, local = geometry(items, order)
                par = []
                for d in range(4):
                    pool = np.concatenate(
                        [
                            t["u"][..., :2].transpose(2, 0, 1)
                            for other, rows in cache.items()
                            if other != key
                            for t in rows[6 * d : 6 * d + 6]
                        ]
                    )
                    par.append(estimate(pool))
                mu, k = [np.repeat(np.stack(s), 6, axis=0).ravel() for s in zip(*par)]
                w = 2 * k * i1e(k) / i0e(k)
                eff = {
                    tag: efficiency(A, M, w)
                    for tag, M in [
                        ("Smooth", D @ basis),
                        ("Channel", D),
                        ("Local", local),
                    ]
                }
                out[family][label][key] = dict(
                    channels=D.shape[1],
                    joint_rank=int(np.linalg.matrix_rank(np.c_[A, D])),
                    smooth_rank=int(np.linalg.matrix_rank(np.c_[A, D @ basis])),
                    spatial=[
                        native(
                            items,
                            A,
                            D @ basis,
                            mu,
                            k,
                            np.repeat(np.arange(len(items)) % 2 == fold, 21),
                        )
                        for fold in [0, 1]
                    ],
                    efficiency=eff,
                    simulation=simulate(A, D, basis, 2800 + j),
                    native=native(items, A, D @ basis, mu, k),
                )
    (OUT / "shared_screen.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    names = list(out)
    for i, (tag, col) in enumerate(
        zip(["Smooth", "Channel", "Local"], ["#00786e", "#875685", "#768792"])
    ):
        vals = [
            100
            * np.mean(
                [r["efficiency"][tag]["mean"] for r in out[name]["Adjacent"].values()]
            )
            for name in names
        ]
        ax[0].bar(np.arange(3) + 0.25 * (i - 1), vals, 0.24, color=col, label=tag)
    for i, (tag, col) in enumerate(
        zip(["Ignore", "Smooth", "Channel"], ["#a46436", "#00786e", "#875685"])
    ):
        vals = [
            np.sqrt(
                np.mean(
                    [
                        r["simulation"]["Smooth"][tag]["speed"] ** 2
                        for r in out[name]["Adjacent"].values()
                    ]
                )
            )
            for name in names
        ]
        ax[1].bar(np.arange(3) + 0.25 * (i - 1), vals, 0.24, color=col, label=tag)
    for i, (tag, col) in enumerate(
        zip(["Fixed", "Speed", "Joint"], ["#768792", "#a46436", "#00786e"])
    ):
        vals = [
            np.mean([r["native"][tag]["test"] for r in out[name]["Adjacent"].values()])
            for name in names
        ]
        ax[2].bar(np.arange(3) + 0.25 * (i - 1), vals, 0.24, color=col, label=tag)
    for a, title, unit in zip(
        ax,
        [
            "A   Information retained",
            "B   Matched simulation",
            "C   Held-out RF phases",
        ],
        ["Mean fraction (%)", "Speed RMSE (m/s)", "Log gain (nats per edge)"],
    ):
        a.set(xticks=range(3), xticklabels=names, ylabel=unit)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.1),
            ncol=3,
            fontsize=8,
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "shared_screen.png", dpi=165)


if __name__ == "__main__":
    run()
