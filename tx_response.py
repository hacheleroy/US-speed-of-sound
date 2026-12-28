"""Cross-fit effective transmit responses by holding out complete RF files."""

import json
import numpy as np
import matplotlib.pyplot as plt
from pulse_field import operator, blocks, conditional, OUT, times

GRID = np.arange(-150, 151, 1)
METHODS = ["Raw", "Gain", "DelayOnly", "GainDelay", "Band", "Neighbor", "NeighborFit"]
DELAY = np.array([60, -40])
GAIN = np.array([0.8, 1.15])


def phase(f, d):
    return np.exp(-2j * np.pi * f[:, None] * d * 1e-9)


def fit(pred, y, f):
    # Equal weight per tile in NMSE. Shapes are tile, frequency, receiver, Tx.
    scale = (abs(y) ** 2).sum((1, 2, 3), keepdims=True).clip(1e-30)
    a = ((abs(pred) ** 2) / scale).sum((0, 2))
    b = ((pred.conj() * y) / scale).sum((0, 2))
    den = a.sum(0).clip(1e-30)
    proj = (phase(f, GRID).conj().T @ b).real
    d = GRID[proj.argmax(0)]
    g = proj.max(0).clip(0) / den
    return dict(
        Raw=np.ones_like(a),
        Gain=b.real.sum(0).clip(0) / den + np.zeros_like(a),
        DelayOnly=phase(f, d),
        GainDelay=phase(f, d) * g,
        Band=b / a.clip(1e-30),
    ), dict(ns=d.tolist(), gain=g.tolist())


def simulate(tile, A, rng):
    # Matched positive control with known transmit perturbations on the targets.
    def noise(s):
        return (rng.normal(size=s) + 1j * rng.normal(size=s)) / np.sqrt(2)

    y = A @ noise(A.shape[-1]) + np.sqrt(0.12) * noise((3, 8, 4))
    y[:, :, 2:] *= (GAIN * phase(tile["freq"], DELAY))[:, None, :]
    return y


def predict(tile, A, y_in):
    # Two observed transmits only, in their original order.
    k, b = blocks(A)
    p = conditional(k, b, y_in.reshape(48), 0.12)[0].reshape(3, 8, 2)
    # Pair corresponding nearby input/output transmits and shift the nominal arrival.
    t = times(tile, np.zeros(1), np.zeros(1))[:, :, 0]
    dt = t[:, 2:] - t[:, :2]
    near = y_in * np.exp(-2j * np.pi * tile["freq"][:, None, None] * dt)
    return p, near


def load(key, rng, folder):
    data = {"Native": [], "Matched": []}
    with np.load(folder / (key + "field.npz")) as x:
        for j in range(24):
            tile = {
                k: x[k][j, 0]
                for k in ("tx", "rx", "center", "normal", "depth", "freq", "ang", "y")
            }
            A = operator(tile, "Wide")
            for tag, y in [("Native", tile["y"]), ("Matched", simulate(tile, A, rng))]:
                p, z = predict(tile, A, y[:, :, :2])
                data[tag].append((p, z, y[:, :, 2:]))
    return tile["freq"], {
        tag: tuple(map(np.stack, zip(*rows))) for tag, rows in data.items()
    }


def metrics(pred, y):
    norm = lambda z: np.sum(abs(z) ** 2, (1, 2, 3))
    err = norm(pred - y) / norm(y)
    return dict(
        nmse=float(err.mean()),
        power=float(norm(pred).sum() / norm(y).sum()),
        overlap=float(
            np.vdot(y, pred).real / max(1e-30, np.linalg.norm(pred) * np.linalg.norm(y))
        ),
        tiles=err.tolist(),
    )


def fold(data, key, tag):
    f, hold = data[key]
    p, z, y = hold[tag]
    train = [v[tag] for k, (freq, v) in data.items() if k != key]
    assert all(np.allclose(freq, f) for freq, _ in data.values())
    u, v, r = map(np.concatenate, zip(*train))
    h, pars = fit(u, r, f)
    other, _ = fit(v, r, f)
    forecasts = {name: p * coef[:, None, :] for name, coef in h.items()}
    forecasts.update(Neighbor=z, NeighborFit=z * other["GainDelay"][:, None, :])
    return dict(
        calibration=pars, metrics={n: metrics(a, y) for n, a in forecasts.items()}
    )


def run():
    from speckle_rf import DIR, UNC, EXTERNAL

    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    rng = np.random.default_rng(11673)
    out = dict(files={}, groups={})
    for group, keys in groups.items():
        data = {k: load(k, rng, DIR) for k in keys}
        for k in keys:
            out["files"][k] = {tag: fold(data, k, tag) for tag in ["Matched", "Native"]}
        print(group, flush=True)
    for name, keys in [("Matched", list(out["files"])), *groups.items()]:
        rows = [
            out["files"][k]["Matched" if name == "Matched" else "Native"]["metrics"]
            for k in keys
        ]
        out["groups"][name] = {
            m: {
                a: float(np.mean([r[m][a] for r in rows]))
                for a in ("nmse", "power", "overlap")
            }
            for m in METHODS
        }
    (OUT / "tx_response.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    plot(out, groups)


def plot(out, groups):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = [
        "#325574",
        "#ca7a38",
        "#9788a5",
        "#008479",
        "#81455d",
        "#748b97",
        "#a29a52",
    ]
    for i, (tag, c) in enumerate(zip(METHODS, colors)):
        r = out["groups"]["Matched"][tag]
        ax[0].barh(i, r["nmse"], color=c)
        for j, metric in enumerate(["nmse", "overlap"], 1):
            vals = [out["groups"][g][tag][metric] for g in groups]
            ax[j].bar(np.arange(3) + 0.12 * (i - 3), vals, 0.117, color=c)
    ax[0].set(yticks=range(len(METHODS)), yticklabels=METHODS, xlabel="Held-out NMSE")
    ax[0].invert_yaxis()
    for a in ax[1:]:
        a.set(xticks=range(3), xticklabels=list(groups))
    ax[1].axhline(1, lw=1, color="k")
    ax[2].axhline(0, lw=1, color="k")
    for a, title in zip(
        ax, ["A   Known gain and delay", "B   Native test NMSE", "C   Real overlap"]
    ):
        a.spines[["right", "top"]].set_visible(False)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "tx_response.png", dpi=165)


if __name__ == "__main__":
    run()
