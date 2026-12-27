"""Test coherent timing errors against amplitude shrinkage on disjoint receivers."""

import json, sys
import numpy as np
from scipy.special import softmax
from correlated import operator, adj, GRID, support, decay, infer, OUT
import matplotlib.pyplot as plt

# Delay in ns at the aperture center, slope in ns per normalized lateral unit.
AXIS = np.arange(-120.0, 121.0, 5.0)
SLOPE = np.arange(-80.0, 81.0, 10.0)
METHODS = ["Raw", "Amplitude", "Delay", "Joint", "Ramp", "Signed"]


def predict(tx, rx, center, normal, depth, freq, angles, y, seed):
    A = operator(tx, rx, center, normal, depth, freq, 0.24, GRID, angles)
    K = (A @ support(depth, 0.24) @ adj(A)) * decay(rx, freq, len(tx))
    lp, p = infer(K, y[:, :32, None])
    pred = np.einsum("s,sfk->fk", softmax(lp[:, 0]), p[..., 0])
    side = np.array([normal[1], -normal[0]])
    x = ((rx[8:] - center) @ side / (0.47 * depth)).repeat(len(tx))
    obs = y[:, 32:]
    err = abs(pred[:, :16] - obs[:, :16]) ** 2
    return [
        dict(
            pred=pred,
            obs=obs,
            x=x,
            freq=freq,
            nmse=err.sum() / (abs(obs[:, :16]) ** 2).sum(),
        )
    ], None


def phase(freq, x, tau, ramp):
    return np.exp(-2j * np.pi * freq[:, :, None] * 1e-9 * (tau + ramp * x[:, None, :]))


def fit(pred, obs, freq, x):
    # Equal weight for every tile, including low-power tiles.
    power = np.sum(abs(obs) ** 2, (1, 2)).clip(min=1e-30)
    ratio = np.mean(np.sum(abs(pred) ** 2, (1, 2)) / power)
    cross = pred * obs.conj() / power[:, None, None]
    assert np.allclose(freq, freq[:1], rtol=1e-10, atol=0)
    f = freq[0]
    delay = np.exp(-2j * np.pi * 1e-9 * AXIS[:, None] * f)
    surface = []
    for b in SLOPE:
        z = (cross * phase(freq, x, 0, b)).sum((0, 2)) / len(x)
        surface.append((delay @ z).real)
    surface = np.stack(surface)
    center = surface[len(SLOPE) // 2]
    i, j = np.unravel_index(surface.argmax(), surface.shape)
    k = center.argmax()

    def gain(z):
        return float(np.clip(z / max(ratio, 1e-20), 0, 2))

    return np.array(
        [
            [1, 0, 0],
            [gain(center[len(AXIS) // 2]), 0, 0],
            [1, AXIS[k], 0],
            [gain(center[k]), AXIS[k], 0],
            [gain(surface[i, j]), AXIS[j], SLOPE[i]],
            [np.clip(center[len(AXIS) // 2] / max(ratio, 1e-20), -2, 2), 0, 0],
        ]
    )


def evaluate(pred, obs, freq, x, params):
    den = (abs(obs) ** 2).sum((1, 2)).clip(min=1e-30)
    return np.stack(
        [
            (abs(a * phase(freq, x, t, b) * pred - obs) ** 2).sum((1, 2)) / den
            for a, t, b in params
        ],
        axis=1,
    )


def audit(p, y, f, x):
    # First four receivers are outer test. Last four are inner calibration.
    def subset(s):
        return p[:, :, s], y[:, :, s], f, x[:, s]

    inner = subset(slice(16, None))
    outer = subset(slice(0, 16))
    params = fit(*inner)
    error = evaluate(*outer, params)
    # Decompose normalized raw error as 1 + forecast power - twice alignment.
    a, b, _, _ = outer
    power = (abs(a) ** 2).sum((1, 2)) / (abs(b) ** 2).sum((1, 2))
    aligned = (1 + power - error[:, 0]) / 2
    return dict(
        parameters=params.tolist(),
        inner=evaluate(*inner, params).mean(0).tolist(),
        outer=error.mean(0).tolist(),
        per_tile=error.tolist(),
        power=power.mean(),
        alignment=aligned.mean(),
    )


def report():
    from speckle_rf import DIR, UNC, EXTERNAL

    result = dict(methods=METHODS, files={}, groups={})
    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    for name, keys in groups.items():
        for key in keys:
            a = np.load(DIR / (key + "screen.npz"))
            r = audit(*[a[k][:, 0] for k in ["pred", "obs", "freq", "x"]])
            # The previous benchmark used exactly the same four outer receivers.
            old = np.load(DIR / (key + "correlated.npz"))["nmse"][:, 4]
            np.testing.assert_allclose(np.array(r["per_tile"])[:, 0], old, rtol=1e-7)
            result["files"][key] = r
        rows = [result["files"][k] for k in keys]
        g = {
            k: np.mean([r[k] for r in rows], axis=0).tolist()
            for k in ["inner", "outer", "power", "alignment"]
        }
        g["wins_vs_amplitude"] = (
            (
                np.array([r["outer"] for r in rows])
                < np.array([r["outer"][1] for r in rows])[:, None]
            )
            .sum(0)
            .tolist()
        )
        result["groups"][name] = g
        print(name, g)
    (OUT / "residual_screen.json").write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )
    plot(result)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11.8, 3.7), layout="constrained")
    groups = list(r["groups"])
    for j, (key, title) in enumerate(
        [("inner", "A   Calibration receivers"), ("outer", "B   Test receivers")]
    ):
        for k, (name, c) in enumerate(
            zip(
                METHODS,
                ["#345576", "#008478", "#ba7337", "#8f5171", "#858993", "#7863ac"],
            )
        ):
            y = [g[key][k] for g in r["groups"].values()]
            ax[j].bar(
                np.arange(3) + 0.14 * (k - 2.5),
                np.array(y) - 1,
                width=0.13,
                bottom=1,
                label=name,
                color=c,
            )
        ax[j].set(
            xticks=range(3),
            xticklabels=groups,
            ylabel="Spectral NMSE",
            ylim=(0.92, 1.39),
        )
        ax[j].axhline(1, lw=1, color="black")
        ax[j].set_title(title, loc="left", weight="bold", fontsize=11)
    ax[0].legend(fontsize=8, ncol=3, frameon=False, loc="upper left")
    ax[2].set_title(
        "C   Does delay help after scaling?", loc="left", weight="bold", fontsize=11
    )
    for k, t, c in zip(range(3), ["U", "S", "W"], ["#345576", "#008478", "#ba7337"]):
        rows = [
            v
            for key, v in r["files"].items()
            if (key[0] if not key.isnumeric() else "U") == t
        ]
        ax[2].scatter(
            [v["parameters"][3][1] for v in rows],
            [v["outer"][1] - v["outer"][3] for v in rows],
            color=c,
            label=groups[k],
            s=38,
            alpha=0.85,
        )
    ax[2].axhline(0, color="black", lw=1)
    ax[2].set(xlabel="Fitted delay (ns)", ylabel="Test NMSE reduction")
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["right", "top"]].set_visible(False)
        a.tick_params(labelsize=9)
    fig.savefig(OUT / "residual_screen.png", dpi=165)


if __name__ == "__main__":
    from speckle_rf import run, UNC, EXTERNAL

    if "--plot" not in sys.argv:
        for key in UNC + list(EXTERNAL):
            run(key, predict, "screen", validation=True)
    report()
