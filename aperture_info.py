"""Prior-predictive design of paired transmissions under uncertain propagation."""

import json
from itertools import combinations
import numpy as np
from scipy.special import softmax, logsumexp, xlogy
import matplotlib.pyplot as plt
from joint_reference import design, adj, cn, POWER, PITCH, C, OUT, geometry, read

SPEED = np.arange(1420.0, 1661.0, 40.0)
PC = softmax(-0.5 * ((SPEED - C) / 60) ** 2)
PG = softmax(-0.5 * ((PITCH - 1) / 0.02) ** 2)
RX = {
    "Centre": [2, 3, 4, 5],
    "Edges": [0, 1, 6, 7],
    "Even": [0, 2, 4, 6],
    "Split": [0, 3, 4, 7],
}
TX = list(combinations(range(4), 2))
PILOT = 96
VALID = 288


def masks():
    return {
        f"{a+1}{b+1} {key}": (np.array(rx)[:, None] * 4 + [a, b]).flatten()
        for a, b in TX
        for key, rx in RX.items()
    }


def evidence(K, Y):
    # Complex normal log likelihood at every speed, stretch and power.
    # Matrix of sample outer products shared over all grid points.
    n = K.shape[-1]
    V = (1 - POWER[:, None, None, None]) * np.eye(n) + POWER[:, None, None, None] * K[
        :, :, None
    ]
    P = np.linalg.inv(V)
    YY = Y[:, :, :, None] * Y[:, :, None, :].conj()
    q = YY.reshape(len(Y), -1) @ P.swapaxes(-1, -2).reshape(-1, 3 * n * n).T
    return -q.real.reshape(len(Y), *V.shape[:3]) - np.linalg.slogdet(V)[1].sum(-1)


def marginal(log):
    return logsumexp(log, axis=-1) - np.log(len(POWER))


def posterior(total):
    return softmax(logsumexp(total + np.log(PG), axis=-1) + np.log(PC), axis=-1)


def information(p):
    return xlogy(p, p / PC).sum(-1) / np.log(2.0)


def sample(A, ic, ig, g):
    n = len(ic)
    r = g.choice(POWER, size=(n, 1, 1))
    v = cn(g, (n, 3, A.shape[-1], 1))
    return np.sqrt(r) * (A[ic, ig] @ v)[..., 0] + np.sqrt(1 - r) * cn(g, (n, 3, 32))


def evaluate(tiles, obs, seed):
    g = np.random.default_rng(seed)
    n = PILOT + VALID
    ic = g.choice(len(PC), size=n, p=PC)
    ig = g.choice(len(PG), size=n, p=PG)
    totals = {key: np.zeros((n + len(obs), len(PC), len(PG))) for key in masks()}
    for j, t in enumerate(tiles):
        A = design(t, SPEED, PITCH)
        Y = np.concatenate([sample(A, ic, ig, g), obs[:, j]])
        K = A @ adj(A)
        for key, idx in masks().items():
            totals[key] += marginal(evidence(K[..., idx[:, None], idx], Y[..., idx]))
        if j % 6 == 5:
            print(j + 1, flush=True)
    return {k: posterior(v) for k, v in totals.items()}, SPEED[ic]


def run():
    archive = json.loads((OUT / "joint_reference.json").read_text())["files"]
    out = dict(
        speed=SPEED.tolist(),
        prior=PC.tolist(),
        rx=RX,
        pilot=PILOT,
        validation=VALID,
        groups={},
    )
    for j, name in enumerate(["Waterloo", "UNC"]):
        files = archive[name]
        keys = list(files)
        tiles = geometry(keys[0])
        Y = np.stack([read(k)[0].reshape(24, 3, 32) for k in keys])
        laws, truth = evaluate(tiles, Y, 51001 + j)
        selected = max(laws, key=lambda k: information(laws[k][:PILOT]).mean())
        # Open the stored independent targets only after the design decision.
        ref = np.array([files[k]["target"] for k in keys])
        group = out["groups"][name] = dict(
            files=keys, target=ref.tolist(), selected=selected, results={}
        )
        sel = information(laws[selected][PILOT : len(truth)])
        for k, p in laws.items():
            val = p[PILOT : len(truth)]
            info = information(val)
            pred = p[len(truth) :] @ SPEED
            row = dict(
                pilot=float(information(p[:PILOT]).mean()),
                bits=float(info.mean()),
                se=float(info.std(ddof=1) / np.sqrt(VALID)),
                delta_se=float((sel - info).std(ddof=1) / np.sqrt(VALID)),
                matched_mae=float(abs(val @ SPEED - truth[PILOT:]).mean()),
                estimate=pred.tolist(),
                mae=float(abs(pred - ref).mean()),
            )
            group["results"][k] = row
        print(name, selected, group["results"][selected], flush=True)
    (OUT / "aperture_info.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (name, group) in enumerate(out["groups"].items()):
        res = group["results"]
        z = np.array([v["bits"] for v in res.values()]).reshape(6, 4)
        im = ax[j].imshow(z, aspect="auto", cmap="Blues", vmin=0)
        ax[j].set(
            xticks=range(4),
            xticklabels=list(RX),
            yticks=range(6),
            yticklabels=[f"{a+1}, {b+1}" for a, b in TX],
            ylabel="TX pair",
            title=f"{name}   |   Information (bits)",
        )
        for (u, v), x in np.ndenumerate(z):
            k = list(res)[4 * u + v]
            mark = "*" if k == group["selected"] else ""
            ax[j].text(
                v,
                u,
                f"{x:.3f}{mark}",
                ha="center",
                va="center",
                color="white" if x > 0.58 * z.max() else "#192943",
                fontsize=9,
            )
        c = ["#017865", "#bd6125"][j]
        ax[2].scatter(
            [r["bits"] for r in res.values()],
            [r["mae"] for r in res.values()],
            color=c,
            label=name,
            alpha=0.6,
        )
        r = res[group["selected"]]
        ax[2].scatter(
            r["bits"], r["mae"], marker="*", s=180, edgecolor="#1b2733", color=c
        )
    ax[2].set(
        xlabel="Information (bits)",
        ylabel="Reference MAE (m/s)",
        title="Independent references",
    )
    ax[2].legend(frameon=False)
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "aperture_info.png", dpi=165)


if __name__ == "__main__":
    run()
