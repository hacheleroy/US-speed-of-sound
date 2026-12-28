"""Cross-fitted complex discrepancy and information-based design on Waterloo."""

import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from aperture_info import (
    SPEED,
    PC,
    PG,
    PITCH,
    POWER,
    PILOT,
    VALID,
    OUT,
    geometry,
    read,
    cn,
    adj,
    masks,
    design,
    sample,
    marginal,
    posterior,
    information,
)

GRID = [0.0, 0.025, 0.05, 0.10, 0.15, 0.25, 0.5, 0.75, 0.9]
NAMES = ["W10", "W13", "W15"]


def empirical(y):
    # Per-band circular second moment with trace fixed to channel count.
    a = y.reshape(-1, 3, 32).transpose(1, 2, 0)
    k = a @ adj(a)
    k = k / (k.trace(axis1=-2, axis2=-1).real[:, None, None] / 32)
    return 0.9 * k + 0.1 * np.eye(32)


def loglike(K, Y, H, w):
    n = K.shape[-1]
    alpha = POWER[:, None, None, None]
    V = (1 - w) * ((1 - alpha) * np.eye(n) + alpha * K[:, :, None]) + w * H
    P = np.linalg.inv(V)
    YY = Y[:, :, :, None] * Y[:, :, None, :].conj()
    q = YY.reshape(len(Y), -1) @ P.swapaxes(-1, -2).reshape(-1, 3 * n * n).T
    return -q.real.reshape(len(Y), *V.shape[:3]) - np.linalg.slogdet(V)[1].sum(-1)


def log_z(total):
    return logsumexp(total + np.log(PC)[:, None] + np.log(PG), axis=(-2, -1))


def tune(Ks, Y):
    # Hold a whole calibration recording out. Four disjoint 8-channel
    # subarrays give a composite prior-predictive score at the design size.
    splits = (
        np.arange(32)
        .reshape(8, 4)
        .transpose()
        .reshape(2, 2, 4, 2)
        .transpose(0, 3, 1, 2)
        .reshape(4, 8)
    )
    scores = []
    for j in range(len(Y)):
        H = empirical(np.delete(Y, j, axis=0))
        values = []
        for w in GRID:
            total = np.zeros((4, len(PC), len(PG)))
            for t, K in enumerate(Ks):
                for b, idx in enumerate(splits):
                    ix = np.ix_(idx, idx)
                    total[b] += marginal(
                        loglike(
                            K[..., ix[0], ix[1]],
                            Y[j : j + 1, t][:, :, idx],
                            H[..., ix[0], ix[1]],
                            w,
                        )
                    )[0]
            values.append(float(log_z(total).mean() / (24 * 3 * 8)))
        scores.append(values)
    return GRID[np.argmax(np.mean(scores, 0))], scores


def evaluate(As, Ks, y, H, w, seed):
    g = np.random.default_rng(seed)
    extra = np.random.default_rng(seed + 1200)
    n = PILOT + VALID
    ic = g.choice(len(PC), size=n, p=PC)
    ig = g.choice(len(PG), size=n, p=PG)
    totals = {key: np.zeros((n + 1, len(PC), len(PG))) for key in masks()}
    L = np.linalg.cholesky(H)
    for t, (A, K) in enumerate(zip(As, Ks)):
        e = (L @ cn(extra, (n, 3, 32, 1)))[..., 0]
        u = np.sqrt(1 - w) * sample(A, ic, ig, g) + np.sqrt(w) * e
        Y = np.concatenate([u, y[None, t]])
        for key, idx in masks().items():
            a, b = np.ix_(idx, idx)
            totals[key] += marginal(loglike(K[..., a, b], Y[..., idx], H[..., a, b], w))
    result = {}
    for key, total in totals.items():
        p = posterior(total)
        score = information(p)
        result[key] = dict(
            pilot=float(score[:PILOT].mean()),
            bits=float(score[PILOT:n].mean()),
            se=float(score[PILOT:n].std(ddof=1) / np.sqrt(VALID)),
            estimate=float(p[-1] @ SPEED),
            logp=float(log_z(total[-1]) / (24 * 3 * 8)),
        )
    return result


def run():
    old = json.loads((OUT / "aperture_info.json").read_text())["groups"]["Waterloo"]
    assert old["files"] == NAMES
    Y = np.stack([read(k)[0].reshape(24, 3, 32) for k in NAMES])
    As = [design(t, SPEED, PITCH) for t in geometry(NAMES[0])]
    Ks = [a @ adj(a) for a in As]
    out = dict(grid=GRID, folds={})
    for j, k in enumerate(NAMES):
        train = np.delete(Y, j, axis=0)
        w, curve = tune(Ks, train)
        print(k, w, curve, flush=True)
        H = empirical(train)
        result = evaluate(As, Ks, Y[j], H, w, 51001)
        selected = max(result, key=lambda t: result[t]["pilot"])
        for key, idx in masks().items():
            total = sum(
                marginal(
                    loglike(
                        K[..., idx[:, None], idx],
                        Y[j : j + 1, t][:, :, idx],
                        H[..., idx[:, None], idx],
                        0.0,
                    )
                )[0]
                for t, K in enumerate(Ks)
            )
            assert np.isclose(
                posterior(total) @ SPEED, old["results"][key]["estimate"][j]
            )
            result[key]["raw_logp"] = float(log_z(total) / (24 * 3 * 8))
        out["folds"][k] = dict(weight=w, curve=curve, selected=selected, results=result)
        print(selected, flush=True)
    # Only now open transmission references for external evaluation.
    ref = np.array(old["target"])
    out["reference"] = ref.tolist()
    for tag in ["Raw", "Corrected"]:
        a = out[tag] = {}
        for key in masks():
            rows = [v["results"][key] for v in out["folds"].values()]
            values = (
                old["results"][key]
                if tag == "Raw"
                else dict(
                    estimate=[r["estimate"] for r in rows],
                    bits=float(np.mean([r["bits"] for r in rows])),
                )
            )
            a[key] = dict(
                bits=values["bits"],
                mae=float(abs(np.array(values["estimate"]) - ref).mean()),
                logp=float(
                    np.mean([r["raw_logp" if tag == "Raw" else "logp"] for r in rows])
                ),
            )
        chosen = [
            old["selected"] if tag == "Raw" else v["selected"]
            for v in out["folds"].values()
        ]
        est = [
            (
                old["results"][key]["estimate"][j]
                if tag == "Raw"
                else out["folds"][NAMES[j]]["results"][key]["estimate"]
            )
            for j, key in enumerate(chosen)
        ]
        out[tag + "_summary"] = dict(
            chosen=chosen,
            estimate=est,
            mae=float(abs(np.array(est) - ref).mean()),
            logp=float(np.mean([v["logp"] for v in a.values()])),
            rho=float(
                spearmanr(
                    [v["bits"] for v in a.values()], [v["mae"] for v in a.values()]
                ).statistic
            ),
        )
        print(tag, out[tag + "_summary"], flush=True)
    (OUT / "discrepancy_design.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for k, row in out["folds"].items():
        ax[0].plot(GRID, np.mean(row["curve"], 0), "o-", label=k)
    ax[0].set(xlabel="Empirical covariance weight", title="Inner log score per entry")
    ax[0].legend(frameon=False, fontsize=9)
    for tag, c, dx in [("Raw", "#42649e", -0.18), ("Corrected", "#00796a", 0.18)]:
        rows = list(out[tag].values())
        ax[1].scatter(
            [r["bits"] for r in rows],
            [r["mae"] for r in rows],
            s=22,
            color=c,
            label=tag,
        )
        ax[2].bar(
            np.arange(3) + dx,
            abs(np.array(out[tag + "_summary"]["estimate"]) - out["reference"]),
            width=0.35,
            color=c,
        )
    ax[1].set(xlabel="Expected information (bits)", title="MAE by mask (m/s)")
    ax[1].legend(frameon=False, fontsize=9)
    ax[2].set(xticks=range(3), xticklabels=NAMES, title="Selected mask error (m/s)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "discrepancy_design.png", dpi=165)


if __name__ == "__main__":
    run()
