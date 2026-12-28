"""Cross-fitted complex RF prediction after marginalizing latent reflectivity."""

import json
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from angular_speed import delays, C
from spectral_prior import model, normalize, TRAIN, TEST, OUT
from pulse_field import times
from local_spectrum import weights, geometry

# Per-frequency matrices. Two conditioning shots and two prediction shots.
A = TRAIN[:16]
B = TEST[:16]
LEVELS = [0.025, 0.10, 0.40]
MODES = ["Born", "Empirical", "Hybrid"]


def tile(t):
    f = t["freq"]
    phase = np.exp(
        2j * np.pi * f[:, None, None] * times(t, np.zeros(1), np.zeros(1))[..., 0]
    ).reshape(3, 32)
    y = normalize(t["y"]) * phase
    M = model(t) * phase[..., None]
    dt = delays(
        t["rx"],
        t["tx"],
        t["center"],
        t["normal"],
        t["depth"],
        np.array([C - 0.01, C + 0.01]),
        t["ang"] if len(t["ang"]) else None,
    )
    slope = 2 * np.pi * f[:, None, None] * (dt[1] - dt[0]).T / 0.02
    return dict(
        y=y,
        K=M @ M.conj().transpose(0, 2, 1),
        g=slope.reshape(3, 32),
        rx=t["rx"],
        freq=f,
        features=geometry(t),
    )


def screen(rows):
    sensors, idx = np.unique(
        np.stack([v["rx"] for v in rows]).reshape(-1, 2), axis=0, return_inverse=True
    )
    x = sensors[:, 0] / abs(sensors[:, 0]).max()
    basis = np.polynomial.chebyshev.chebvander(x, 4)[:, 1:]
    basis -= basis.mean(0)
    # Parameters have scales of 40 m/s and 10 ns.
    g = np.stack([r["g"] for r in rows])
    f = np.stack([r["freq"] for r in rows])
    D = (
        2
        * np.pi
        * 1e-8
        * f[:, :, None, None]
        * np.repeat(basis[idx.reshape(len(rows), 8)], 4, axis=1)[:, None]
    )
    return np.concatenate(
        [40 * g[..., None] * np.eye(len(rows))[:, None, None], D], axis=-1
    )


def covariance(rows, pool):
    # Independent Gaussian diffuse component learned in the nominal focus basis.
    f = np.stack([r["features"] for r in pool])
    z = np.stack([r["y"] for r in pool])
    emp = []
    for r in rows:
        w = weights(f, r["features"])
        v = z.transpose(1, 2, 0)
        emp.append((v * w) @ v.conj().transpose(0, 2, 1))
    physics = np.stack([r["K"] for r in rows])
    empirical = np.stack(emp)
    return dict(Born=physics, Empirical=empirical, Hybrid=0.5 * (physics + empirical))


def conditional(K):
    aa = K[..., A[:, None], A]
    ba = K[..., B[:, None], A]
    bb = K[..., B[:, None], B]
    P = np.linalg.inv(aa)
    W = ba @ P
    S = bb - W @ ba.conj().swapaxes(-2, -1)
    return P, W, S


def mv(M, x):
    return (M @ x[..., None])[..., 0]


def objective(b, y, P, J):
    # Real derivatives of the complex Gaussian quadratic form.
    q = y * np.exp(1j * (J @ b))
    a = q.conj() * mv(P, q)
    return a.real.sum() + 0.5 * b @ b, 2 * np.einsum("ijk,ijkl->l", a.imag, J) + b


def infer(y, P, J, mode):
    n = len(y)
    ids = {
        "Fixed": [],
        "Speed": list(range(n)),
        "Delay": list(range(n, n + 4)),
        "Joint": list(range(n + 4)),
    }[mode]
    b = np.zeros(n + 4)
    if ids:
        fit = minimize(
            objective,
            np.zeros(len(ids)),
            args=(y, P, J[..., ids]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-3, 3)] * len(ids),
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        b[ids] = fit.x
    return b


def score(y, J, Cov, mode):
    P, W, S = Cov
    b = infer(y[..., A], P, J[..., A, :], mode)
    z = y * np.exp(1j * (J @ b))
    ref = z[..., B]
    err = ref - mv(W, z[..., A])
    # Conditional log density minus white baseline, constants cancel.
    power = (abs(ref) ** 2).sum((1, 2))
    dev = (err.conj() * mv(np.linalg.inv(S), err)).real.sum((1, 2))
    ld = np.linalg.slogdet(S)[1].sum(1)
    nmse = (abs(err) ** 2).sum((1, 2)) / power
    return dict(
        gain=np.round((power - dev - ld) / 48, 8).tolist(),
        nmse=np.round(nmse, 8).tolist(),
        speed=np.round(40 * b[:-4], 5).tolist(),
        screen=np.round(10 * b[-4:], 5).tolist(),
    )


def run():
    from speckle_rf import DIR

    prev = json.loads((OUT / "local_spectrum.json").read_text())
    output = {}
    for name, records in prev["files"].items():
        data = {}
        for key in records:
            with np.load(DIR / (key + "field.npz")) as src:
                data[key] = [
                    tile(
                        {
                            s: src[s][i, 0]
                            for s in [
                                "tx",
                                "rx",
                                "ang",
                                "center",
                                "normal",
                                "depth",
                                "freq",
                                "y",
                            ]
                        }
                    )
                    for i in range(24)
                ]
        output[name] = {}
        for key, rows in data.items():
            J = screen(rows)
            y = np.stack([r["y"] for r in rows])
            pool = [r for k, a in data.items() if k != key for r in a]
            results = output[name][key] = {}
            for label, K in covariance(rows, pool).items():
                levels = results[label] = {}
                for alpha in LEVELS:
                    cov = conditional((1 - alpha) * np.eye(32) + alpha * K)
                    levels[alpha] = {
                        mode: score(y, J, cov, mode)
                        for mode in ["Fixed", "Speed", "Delay", "Joint"]
                    }
                    if alpha == 0.1:
                        # Keep held-out correlations but discard all cross-shot prediction.
                        full = (1 - alpha) * np.eye(32) + alpha * K
                        p, w, c = cov
                        levels[alpha]["Marginal"] = score(
                            y, J, (p, 0 * w, full[..., B[:, None], B]), "Fixed"
                        )
                        initial = np.asarray(levels[alpha]["Joint"]["speed"])
                        shifts = []
                        for sign in [-1, 1]:
                            rotation = J[..., : len(rows)].sum(-1)
                            z = y * np.exp(-1j * sign * rotation)
                            b = infer(z[..., A], p, J[..., A, :], "Joint")
                            shifts.append((40 * b[:-4] - initial).mean())
                        levels[alpha]["shift"] = shifts
                    else:
                        for rec in levels[alpha].values():
                            for k in ["speed", "screen"]:
                                del rec[k]
                            for k in ["nmse", "gain"]:
                                rec[k] = float(np.mean(rec[k]))
            print(name, key, flush=True)
    (OUT / "complex_screen.json").write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False)
    )
    plot(output)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")

    def avg(name, model, a, mode, q):
        return np.mean([np.mean(r[model][a][mode][q]) for r in out[name].values()])

    for i, (tag, c) in enumerate(zip(MODES, ["#ae7139", "#886185", "#007a71"])):
        ax[0].bar(
            np.arange(3) + 0.25 * (i - 1),
            [avg(n, tag, 0.1, "Joint", "gain") for n in out],
            0.24,
            color=c,
            label=tag,
        )
    for i, (mode, c) in enumerate(
        zip(
            ["Fixed", "Speed", "Delay", "Joint"],
            ["#647480", "#ae7139", "#886185", "#007a71"],
        )
    ):
        ax[1].bar(
            np.arange(3) + 0.2 * (i - 1.5),
            [avg(n, "Hybrid", 0.1, mode, "nmse") - 1 for n in out],
            0.19,
            color=c,
            label=mode,
        )
    for a in ax[:2]:
        a.set(xticks=range(3), xticklabels=list(out))
        a.axhline(0, color="#53626f", lw=0.8)
        a.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=2,
            fontsize=8,
        )
    for n, c in zip(out, ["#886185", "#ae7139", "#007a71"]):
        ax[2].plot(
            LEVELS,
            [avg(n, "Hybrid", a, "Joint", "gain") for a in LEVELS],
            "-o",
            label=n,
            color=c,
        )
    ax[2].set(
        xscale="log",
        xticks=LEVELS,
        xticklabels=["0.025", "0.10", "0.40"],
        xlabel="Structured fraction",
    )
    ax[2].legend(frameon=False)
    ax[2].axhline(0, ls=":", color="#647480")
    for a, title, unit in zip(
        ax,
        [
            "A   Joint fit, 10% structure",
            "B   Hybrid prediction",
            "C   Hybrid sensitivity",
        ],
        ["Log gain (nats/sample)", "NMSE minus one", "Log gain (nats/sample)"],
    ):
        a.set(ylabel=unit)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "complex_screen.png", dpi=165)


if __name__ == "__main__":
    run()
