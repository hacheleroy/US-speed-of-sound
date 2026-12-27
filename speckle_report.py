"""Summarize speed and unseen RF prediction without tuning against reference maps."""

import json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from speckle_model import GRID
from native_data import DIR, UNC, EXTERNAL
from native_math import rms
from continuous_echo import OUT


def main():
    files = {}
    targets = []
    estimates = {
        k: [] for k in ["1540", "1520", "Narrow", "Wide", "NarrowGlobal", "WideGlobal"]
    }
    for key in UNC + list(EXTERNAL):
        a = np.load(DIR / (key + "speckle.npz"))
        ref = a["ref"]
        r = dict(
            local=a["mean"].tolist(),
            global_mode=GRID[a["loglik"].sum(0).argmax(1)].tolist(),
            posterior_mean=(softmax(a["loglik"].sum(0), axis=1) @ GRID).tolist(),
            edge_fraction=a["edge"].mean(0).tolist(),
            nmse=a["nmse"].mean(0).tolist(),
            fixed=a["fixed"].mean(0).tolist(),
            reference=ref.tolist() if np.isfinite(ref).all() else None,
        )
        files[key] = r
        if key in UNC:
            targets.append(ref.flatten())
            for k in ["1540", "1520"]:
                estimates[k].append(np.full(24, float(k)))
            for i, k in enumerate(["Narrow", "Wide"]):
                estimates[k].append(a["mean"][:, i])
                estimates[k + "Global"].append(np.full(24, r["posterior_mean"][i]))
    metrics = {}
    for name, v in estimates.items():
        diff = np.array(v) - targets
        metrics[name] = dict(
            path_rmse=rms(diff),
            centered=rms(diff - diff.mean(1, keepdims=True)),
            bias=diff.mean(),
        )
    s = (
        np.load(DIR / (UNC[0] + "speckle.npz"))["sims"]
        .transpose(1, 0, 2)
        .reshape(7, -1)
    )
    sim = {
        name: rms(x - s[0])
        for name, x in zip(
            ["Known", "Unknown", "UnknownScale", "WrongWidth", "Flat"],
            [*s[1:5], np.full_like(s[0], 1520)],
        )
    }
    sim["nmse"] = s[5:].mean(1).tolist()
    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    aggregate = {
        g: {
            k: np.mean([files[i][k] for i in ids], 0).tolist()
            for k in ["nmse", "fixed", "edge_fraction"]
        }
        for g, ids in groups.items()
    }
    print(sim, metrics, aggregate)
    (OUT / "speckle.json").write_text(
        json.dumps(
            dict(matched=sim, native=metrics, groups=aggregate, files=files),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 4), layout="constrained")
    cols = ["#374e73", "#008374", "#d57f35"]
    vals = [sim[k] for k in ["Known", "UnknownScale", "WrongWidth", "Flat"]]
    bars = ax[0].bar(range(4), vals, color=[cols[0], cols[1], cols[2], "#9197a2"])
    ax[0].bar_label(bars, fmt="%.1f", fontsize=9)
    ax[0].set_ylim(0, 1.19 * max(vals))
    ax[0].set_xticks(range(4), ["Known", "Inferred", "Wider", "Prior"])
    ax[0].set_title("A   Simulated speed RMSE (m/s)", fontsize=11)
    for j, (key, label) in enumerate(
        zip(["path_rmse", "centered"], ["Absolute", "Mean removed"])
    ):
        ax[1].bar(
            np.arange(4) + 0.19 * (j - 0.5),
            [metrics[k][key] for k in ["1540", "1520", "Narrow", "Wide"]],
            0.37,
            label=label,
            color=cols[j],
        )
    ax[1].set_xticks(range(4), ["1540", "1520", "Narrow", "Wide"])
    ax[1].set_title("B   UNC path RMSE (m/s)", fontsize=11)
    for j, label in enumerate(["Narrow", "Wide"]):
        ax[2].bar(
            np.arange(4) + 0.19 * (j - 0.5),
            [sim["nmse"][j]] + [a["nmse"][j] for a in aggregate.values()],
            0.37,
            label=label,
            color=cols[j + 1],
        )
    ax[2].axhline(1, color=".25", ls=":")
    ax[2].set_xticks(range(4), ["Sim.", "UNC", "Stanford", "Waterloo"])
    ax[2].set_title("C   Held-out frequency NMSE", fontsize=11)
    for a in ax:
        a.spines[["right", "top"]].set_visible(False)
        a.tick_params(axis="x", labelsize=8.5)
    for a in ax[1:]:
        a.legend(frameon=False, ncol=2, fontsize=8)
        a.set_ylim(top=1.19 * a.get_ylim()[1])
    fig.savefig(OUT / "speckle.png", dpi=170)


if __name__ == "__main__":
    main()
