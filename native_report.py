"""Contrast an RF coherence objective with a scalar and a generative prior."""

import json
import numpy as np

import matplotlib.pyplot as plt
from fine_smc import fit, decode, OUT
from native_focus import UNC, EXTERNAL, DIR, DEPTH, SPEED


from native_math import path, layers, rms, infer


def main():
    g = np.random.default_rng(535)
    n = 32768
    v = decode(fit(), g.normal(size=(n, 24))).reshape(n, 4, 6)
    offset = g.uniform(1380, 1660, (n, 1, 1))
    candidates = {"Scalar": offset + np.zeros_like(v), "Flow": offset + v}
    report = {}
    for k in UNC + list(EXTERNAL):
        rows = {}
        for mode in (["raw", "band", "time"] if k.startswith("W") else ["raw", "time"]):
            a = np.load(DIR / (k + mode + ".npz"))
            c = a["curves"]
            row = dict(
                global_speed=int(SPEED[c.mean((0, 1)).argmax()]),
                folds=SPEED[c.mean(1).argmax(-1)].tolist(),
                depth=SPEED[c.mean(0).reshape(4, 6, -1).mean(1).argmax(-1)].tolist(),
            )
            ref = a["ref"]
            if k in UNC:
                truth = layers(ref)
                estimates = {
                    "1540": (np.full((4, 6), 1540.0), np.full((4, 6), 1540.0), None)
                }
                for tag, bank in candidates.items():
                    estimates[tag] = infer(c.mean(0), bank, 0.5)
                estimates["Flow1"] = infer(c.mean(0), candidates["Flow"], 1.0)
                row["reference"] = ref.tolist()
                row["slabs"] = truth.tolist()
                row["methods"] = {}
                for name, (u, b, ess) in estimates.items():
                    row["methods"][name] = dict(
                        path_rmse=rms(u - ref),
                        slab_rmse=rms(b - truth),
                        centered_rmse=rms((b - b.mean()) - (truth - truth.mean())),
                        ess=ess,
                        estimate=b.tolist(),
                    )
            else:
                row["reference"] = float(ref) if np.isfinite(ref) else None
            rows[mode] = row
        report[k] = rows
        print(k, [(m, v["global_speed"]) for m, v in rows.items()], flush=True)
    stats = {}
    for mode in ["raw", "time"]:
        stats[mode] = {}
        for name in estimates:
            stats[mode][name] = {
                key: rms(np.array([report[k][mode]["methods"][name][key] for k in UNC]))
                for key in ["path_rmse", "slab_rmse", "centered_rmse"]
            }
    for mode in stats:
        for name in estimates:
            fields = [report[k][mode] for k in UNC]
            diff = np.array(
                [
                    np.array(f["methods"][name]["estimate"]) - np.array(f["slabs"])
                    for f in fields
                ]
            )
            stats[mode][name]["below_first_rmse"] = rms(diff[:, 1:])
    print(stats)
    (OUT / "native.json").write_text(
        json.dumps(dict(metrics=stats, files=report), indent=2, allow_nan=False) + "\n"
    )
    plot(report, stats)


def plot(report, stats):
    fig = plt.figure(figsize=(11, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[0.75, 1.3])
    first = report[UNC[0]]["raw"]
    axes = []
    for i, tag in enumerate(["Reference", "Scalar", "Flow", "Flow1"]):
        a = fig.add_subplot(grid[0, i])
        axes.append(a)
        mat = first["slabs"] if i == 0 else first["methods"][tag]["estimate"]
        im = a.imshow(mat, cmap="viridis", vmin=1400, vmax=1530)
        a.set_title(
            ["UNC 1001 reference", "Scalar", "Flow, weight 0.5", "Flow, weight 1"][i],
            fontsize=10,
        )
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.88, label="m/s", extend="both")
    a = fig.add_subplot(grid[1, :2])
    for j, key in enumerate(["slab_rmse", "centered_rmse"]):
        bars = a.bar(
            np.arange(4) + 0.18 * (2 * j - 1),
            [v[key] for v in stats["raw"].values()],
            0.35,
            label=["Absolute", "Mean removed"][j],
            color=["#255175", "#d1833a"][j],
        )
        a.bar_label(bars, fmt="%.1f", fontsize=8)
    a.set_xticks(range(4), ["1540", "Scalar", "Flow 0.5", "Flow 1"])
    a.set_title("A   Layer RMSE on eight UNC files (m/s)", fontsize=11)
    a.legend(frameon=False, fontsize=9)
    b = fig.add_subplot(grid[1, 2:])
    for j, key in enumerate(["raw", "band", "time", "reference"]):
        for i, k in enumerate(EXTERNAL):
            if key == "band" and key not in report[k]:
                continue
            val = (
                report[k][key]["global_speed"]
                if key != "reference"
                else report[k]["raw"]["reference"]
            )
            if val is None:
                continue
            b.scatter(
                i + (j - 1.5) * 0.16,
                val,
                marker=["o", "s", "^", "x"][j],
                color=["#255175", "#008578", "#d1833a", "black"][j],
                label=(
                    ["Raw", "Filtered", "Time", "Reference"][j] if k == "W10" else None
                ),
            )
    b.set_xticks(range(len(EXTERNAL)), ["ATS", "P4", "P5", "W10", "W13", "W15"])
    b.set_title("B   Global focusing speed (m/s)", fontsize=11)
    b.set_ylim(1350, 1750)
    b.legend(ncol=4, frameon=False, fontsize=8, loc="upper center")
    for ax in [a, b]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "native.png", dpi=180)


if __name__ == "__main__":
    main()
