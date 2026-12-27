"""Summarize paired map errors and between-run discrepancies."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from fine_smc import OUT, N, BETAS
from unc_maps import FILES


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def main():
    v = np.load("fine_truth.npy")
    methods = ["IS24", "SMC6", "SMC24"]
    report = dict(candidates=N * (1 + 2 * len(BETAS)), files=list(FILES))
    estimates = {}
    for family, sl in [("Shapes", slice(0, 12)), ("UNC", slice(12, 24))]:
        scores = {"Flat": rms(v[sl])}
        err = {}
        for key in methods:
            a = np.load("fine_" + key + ".npy")[sl]
            diag = json.loads(Path("diag_" + key + ".json").read_text())[sl]
            estimates[key] = a.mean(1)
            err[key] = np.mean((a.mean(1) - v[sl]) ** 2, 1)
            scores[key] = dict(
                rmse=rms(a.mean(1) - v[sl]),
                replica=rms(a[:, 0] - a[:, 1]),
                per_map=np.sqrt(err[key]).tolist(),
                medians={
                    k: float(np.median([d[k] for row in diag for d in row]))
                    for k in diag[0][0]
                },
            )
        ix = np.random.default_rng(720).integers(12, size=(4000, 12))
        for tag in methods[:2]:
            delta = np.sqrt(err["SMC24"][ix].mean(1)) - np.sqrt(err[tag][ix].mean(1))
            scores["SMC24_minus_" + tag] = np.quantile(delta, [0.025, 0.975]).tolist()
        report[family] = scores
    (OUT / "fine.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig = plt.figure(figsize=(11, 5), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[0.9, 1.2])
    axes = []
    for i, (name, m) in enumerate(
        zip(
            [
                "UNC 1001 contrast",
                "Direct, 24 cells",
                "Sequential, 6 cells",
                "Sequential, 24 cells",
            ],
            [v[12], *[estimates[k][0] for k in methods]],
        )
    ):
        ax = fig.add_subplot(grid[0, i])
        axes.append(ax)
        im = ax.imshow(m.reshape(4, 6), cmap="RdBu_r", vmin=-60, vmax=60)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, label="m/s", shrink=0.85, extend="both")
    for j, (key, title) in enumerate(
        [("rmse", "Map error (m/s)"), ("replica", "Disagreement between runs (m/s)")]
    ):
        ax = fig.add_subplot(grid[1, 2 * j : 2 * j + 2])
        for i, (tag, color) in enumerate(
            zip(methods, ["#486688", "#d7843a", "#007969"])
        ):
            bars = ax.bar(
                np.arange(2) + (i - 1) * 0.25,
                [report[f][tag][key] for f in ["Shapes", "UNC"]],
                0.235,
                color=color,
                label=tag,
            )
            ax.bar_label(bars, fmt="%.1f", fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.set_xticks([0, 1], ["Synthetic shapes", "UNC patterns"])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        if not j:
            ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper left")
    fig.savefig(OUT / "fine.png", dpi=175)


if __name__ == "__main__":
    main()
