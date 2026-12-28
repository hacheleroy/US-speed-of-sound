"""Generate unobserved matrix entries directly from empirical complex field modes."""

import json
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from frequency_prior import audit, conditional, adj
from complex_screen import tile, screen, OUT
from pathlib import Path
from spectral_prior import TRAIN, TEST, cn
from local_spectrum import weights

GRID = list(product([4, 12, 96], [0.025, 0.10, 0.25, 0.5]))
BLOCK = np.kron(np.eye(3), np.ones((32, 32)))


def read(key):
    # Reuse the nominal phase and delay derivatives only. Discard tile's Born K.
    with np.load(Path("native") / (key + "field.npz")) as src:
        data = {
            s: src[s][:, 0]
            for s in ("tx", "rx", "ang", "center", "normal", "depth", "freq", "y")
        }
    rows = [tile(dict(zip(data, values))) for values in zip(*data.values())]
    return (
        np.stack([r["y"].ravel() for r in rows]),
        np.stack([r["features"] for r in rows]),
        screen(rows).reshape(24, 96, 28),
    )


def modes(Y, f, local):
    # Equal weight per recording, geometry kernel within each recording.
    z = Y.reshape(-1, 96)
    W = (
        np.stack([weights(f, x) for x in f])
        if local
        else np.full((1, len(f)), 1 / len(f))
    )
    w = np.tile(W, (1, len(Y))) / len(Y)
    S = (z.T[None] * w[:, None]) @ z.conj()
    d, v = np.linalg.eigh(S)
    return v * np.sqrt(d.clip(0))[:, None, :]


def covariance(V, n, r, a):
    U = V[:, :, -r:]
    K = (1 - a) * np.eye(96) + a * (U @ adj(U))
    return np.broadcast_to(K, (n, 96, 96))


def tune(Y, f, local):
    if len(Y) < 2:
        raise ValueError("Need at least two training files")
    scores = []
    for i, y in enumerate(Y):
        V = modes(np.delete(Y, i, axis=0), f, local)
        scores.append(
            [conditional(covariance(V, len(f), r, a), y)["gain"] for r, a in GRID]
        )
    mean = np.mean(scores, 0)
    return GRID[np.argmax(mean)], mean.tolist()


def forecast(K, observed):
    A = K[:, TRAIN[:, None], TRAIN]
    B = K[:, TEST[:, None], TRAIN]
    W = B @ np.linalg.inv(A)
    return (W @ observed[..., None])[..., 0], K[:, TEST[:, None], TEST] - W @ adj(B)


def sample(mu, S, rng, draws):
    return mu + (np.linalg.cholesky(S) @ cn(rng, (draws, *mu.shape, 1)))[..., 0]


def assess(K, y, J):
    result = audit(K, y, J)
    mu, S = forecast(K, y[:, TRAIN])
    d = abs(y[:, TEST] - mu) ** 2 / S.diagonal(axis1=-2, axis2=-1).real
    result["coverage80"] = float(np.mean(d < -np.log(0.2)))
    draws = sample(mu, S, np.random.default_rng(591), 32)
    result["draw_power"] = float(np.mean(abs(draws) ** 2))
    result["target_power"] = float(np.mean(abs(y[:, TEST]) ** 2))
    return result


def run():
    # The archived point-scatterer model is scored on exactly the same files.
    ref = json.loads((OUT / "frequency_prior.json").read_text())
    out = {}
    for name, records in ref.items():
        data = [read(k) for k in records]
        Y = np.stack([v[0] for v in data])
        f, J = data[0][1:]
        assert all(np.allclose(f, x) and np.allclose(J, j) for _, x, j in data)
        sub = out[name] = {}
        for i, k in enumerate(records):
            train = np.delete(Y, i, axis=0)
            item = sub[k] = dict(Born=records[k]["Learned"])
            for tag in ("Pooled", "Local"):
                local = tag == "Local"
                (r, a), scores = tune(train, f, local)
                V = modes(train, f, local)
                K = covariance(V, len(f), r, a)
                item[tag] = dict(assess(K, Y[i], J), rank=r, fraction=a, inner=scores)
                if local:
                    item["Split"] = assess(BLOCK * K, Y[i], J)
                    item["Fixed"] = assess(
                        BLOCK * covariance(V, len(f), 96, 0.1), Y[i], J
                    )
            print(name, k, r, a, item["Local"]["gain"], flush=True)
    (OUT / "matrix_field.json").write_text(
        json.dumps(dict(grid=GRID, files=out), allow_nan=False)
    )
    plot(out)


def plot(out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    x = np.arange(len(out))
    for ax, title, key, base in zip(
        axes,
        [
            "Hidden log gain (nats/sample)",
            "Hidden normalized MSE",
            "Speed response to ±5 m/s",
        ],
        ["gain", "nmse", "slope"],
        [0, 1, 0],
    ):
        ax.axhline(base, color="#555555", lw=0.8)
        for i, (tag, color) in enumerate(
            zip(
                ["Born", "Pooled", "Split", "Local", "Fixed"],
                ["#7b8498", "#4163a7", "#d47736", "#00857c", "#9d3e6e"],
            )
        ):
            for j, group in enumerate(out.values()):
                values = [
                    v[tag]["four"][key] if key == "slope" else v[tag][key]
                    for v in group.values()
                ]
                pos = j + (i - 2) * 0.16
                ax.scatter(
                    np.full(len(values), pos), values, color=color, s=15, alpha=0.43
                )
                ax.scatter(
                    pos,
                    np.mean(values),
                    color=color,
                    s=180,
                    marker="_",
                    linewidths=3,
                    label=tag if j == 0 else None,
                )
        ax.set_xticks(x, out.keys())
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(OUT / "matrix_field.png", dpi=180)


if __name__ == "__main__":
    run()
