"""Predict two hidden transmissions with local spectral covariance, by file."""

import json
import numpy as np
import matplotlib.pyplot as plt
from spectral_prior import (
    model,
    normalize,
    moments,
    fit,
    covariance,
    predict,
    TRAIN,
    TEST,
    OUT,
)
from pulse_field import times

RIDGE = [0.12, 1.0, 10.0, 100.0, None]
TAGS = ["Global", "Local", "Tuned", "Pooled", "Separate", "Joint"]


def geometry(t):
    # Scales: one depth step, 6 mm laterally, 0.1 rad in normal and
    # 0.08 RMS direction cosine across each transmit / receive aperture.
    n = t["normal"]
    z = t["center"] + t["depth"] * n
    tangent = np.array([n[1], -n[0]])

    def look(a):
        u = z - a
        return u @ tangent / np.linalg.norm(u, axis=1)

    tx = (
        look(t["tx"])
        if not len(t["ang"])
        else np.stack([np.sin(t["ang"]), np.cos(t["ang"])], 1) @ tangent
    )
    return np.r_[
        t["depth"] / 0.008,
        t["center"] / 0.006,
        n / 0.1,
        tx / (0.08 * 2),
        look(t["rx"]) / (0.08 * np.sqrt(8)),
    ]


def weights(f, x):
    d = np.sum((f - x) ** 2, axis=1)
    w = np.exp(-0.5 * (d - d.min()))
    return w / w.sum()


def tile(t):
    a = model(t)
    y = normalize(t["y"])
    tau = times(t, np.zeros(1), np.zeros(1))[..., 0]
    phase = np.exp(2j * np.pi * t["freq"][:, None, None] * tau)
    # Remove nominal propagation before pooling actual complex channel data.
    return dict(
        feature=geometry(t),
        moment=moments(a, y),
        a=a,
        y=y.ravel(),
        z=(y.ravel() * phase.ravel()),
    )


def losses(K, y, levels):
    obs = y[TRAIN]
    ref = y[TEST]
    P = K[np.ix_(TEST, TRAIN)]
    S = K[np.ix_(TRAIN, TRAIN)]
    d, U = np.linalg.eigh(S)
    b = (P @ U) * (U.conj().T @ obs)[None]
    return [
        (
            float(np.sum(abs(b @ (1 / (d + l)) - ref) ** 2) / np.sum(abs(ref) ** 2))
            if l is not None
            else 1.0
        )
        for l in levels
    ]


def evaluate(test, pool):
    f = np.stack([r["feature"] for r in pool])
    z = np.stack([r["z"] for r in pool])
    m = np.stack([r["moment"] for r in pool])
    q = fit(m)
    mask = np.kron(np.eye(3), np.ones((32, 32)))
    pooled = z.T @ z.conj() / len(z)
    rows = []
    for r in test:
        w = weights(f, r["feature"])
        local = fit(m * w[:, None, None, None])
        K = (z.T * w) @ z.conj()
        a, y = r["a"], r["y"]
        row = dict(
            Global=losses(covariance(a, q), y, [0.12]),
            Local=losses(covariance(a, local), y, [0.12]),
            Tuned=losses(covariance(a, local), y, RIDGE),
            Pooled=losses(pooled * mask, r["z"], RIDGE),
            Separate=losses(K * mask, r["z"], RIDGE),
            Joint=losses(K, r["z"], RIDGE),
            neighbors=float(1 / (w @ w)),
            q=[local.real.tolist(), local.imag.tolist()],
        )
        rows.append(row)
    return rows


def study(data):
    # Exclude each target file even from the inner regularization search.
    def fold(k, exclude):
        pool = [
            r for name, val in data.items() if name not in {k, exclude} for r in val
        ]
        return evaluate(data[k], pool)

    out = {}
    for k in data:
        inner = [r for j in data if j != k for r in fold(j, k)]
        risk = {tag: np.mean([r[tag] for r in inner], 0).tolist() for tag in TAGS[2:]}
        ids = {tag: int(np.argmin(risk[tag])) if tag in risk else 0 for tag in TAGS}
        test = fold(k, None)
        selected = {tag: [r[tag][ids[tag]] for r in test] for tag in TAGS}
        out[k] = dict(validation=risk, indices=ids, rows=test, selected=selected)
    return out


def run():
    from speckle_rf import DIR, UNC, EXTERNAL

    groups = dict(
        UNC=UNC,
        Stanford=[k for k in EXTERNAL if k.startswith("S")],
        Waterloo=[k for k in EXTERNAL if k.startswith("W")],
    )
    result = {}
    for label, keys in groups.items():
        data = {}
        for k in keys:
            with np.load(DIR / (k + "field.npz")) as source:
                a = {
                    s: source[s][:, 0]
                    for s in [
                        "tx",
                        "rx",
                        "center",
                        "normal",
                        "depth",
                        "freq",
                        "ang",
                        "y",
                    ]
                }
            assert np.allclose(
                a["depth"].reshape(4, 6), np.arange(12, 37, 8)[:, None] / 1000
            )
            data[k] = [tile({s: v[j] for s, v in a.items()}) for j in range(24)]
        result[label] = study(data)
        print(label, flush=True)
    save(result)


def save(result):
    summary = {}
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained", sharey=True)
    for a, (label, files) in zip(ax, result.items()):
        summary[label] = {}
        for tag, color, mark in zip(
            TAGS,
            ["grey", "grey", "#977249", "#673f75", "#27547c", "#118576"],
            ["", "", "o", "^", "s", "+"],
        ):
            e = np.array([r["selected"][tag] for r in files.values()])
            summary[label][tag] = float(e.mean())
            if tag in TAGS[:2]:
                continue
            a.plot(
                [12, 20, 28, 36],
                e.reshape(-1, 4, 6).mean((0, 2)),
                label=tag,
                marker=mark,
                color=color,
            )
        a.axhline(1, color="grey", ls="--", lw=1)
        a.set(xticks=[12, 20, 28, 36], xlabel="Depth (mm)")
        a.set_title(label, loc="left", weight="bold")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Held-out transmission NMSE")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(OUT / "local_spectrum.png", dpi=165)
    print(summary)
    (OUT / "local_spectrum.json").write_text(
        json.dumps(dict(ridge=RIDGE, summary=summary, files=result), allow_nan=False)
    )


if __name__ == "__main__":
    run()
