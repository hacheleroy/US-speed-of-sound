"""Frozen full and compressed receive-angle tests and uncertainty checks."""

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from .data import OUT, ROWS
from .metrics import describe, read, paired, write, deterministic, keys
from .point import Correction, inputs, predict
from .flow import Velocity, sample, summarize


def interval(y, lo, hi):
    hit = (y >= lo) & (y <= hi)
    return dict(
        coverage=float(hit.mean()),
        width=float((hi - lo).mean()),
        per_case=hit.mean((1, 2)).tolist(),
        by_depth=[float(a.mean()) for a in np.split(hit, 4, axis=1)],
    )


def audit(d, samples, q):
    y = d["target"]
    row = summarize(d, samples)
    lo, hi = np.quantile(samples, [0.05, 0.95], axis=1)
    row["raw"] = interval(y, lo, hi)
    mean = samples.mean(1)
    radius = samples.std(1) * q
    row["rescaled"] = interval(y, mean - radius, mean + radius)
    a, b = np.quantile(samples.mean((2, 3)), [0.05, 0.95], axis=1)
    row["map_mean_coverage"] = float(np.mean((y.mean((1, 2)) >= a) & (y.mean((1, 2)) <= b)))
    return row


def maps(test, example):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.25), layout="constrained", sharex=True, sharey=True)
    axes[0, 0].set_ylabel("Wide Rx depth (mm)")
    axes[1, 0].set_ylabel("Narrow Rx depth (mm)")
    for k, (mode, fields) in enumerate(example.items()):
        for i, (name, field) in enumerate(fields.items()):
            ax = axes[k, i]
            bound = (0, 35) if i == 4 else (float(test.mean()) - 42, float(test.mean()) + 42)
            im = ax.imshow(
                field,
                extent=(-18, 18, 40.66, -0.29),
                cmap="magma" if i == 4 else "viridis",
                vmin=bound[0],
                vmax=bound[1],
            )
            if not k:
                ax.set_title(name)
            if k:
                ax.set_xlabel("x (mm)")
            if i == 3:
                fig.colorbar(im, ax=axes[k, :4], label="m/s", shrink=0.8, extend="both")
            if i == 4:
                fig.colorbar(im, ax=ax, label="m/s", shrink=0.8, extend="max")
    fig.savefig(OUT / "maps.png", dpi=135)
    plt.close(fig)


def plot(report):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (mode, color) in enumerate([("wide", "#156e78"), ("narrow", "#b34e28")]):
        row = report[mode]
        for ax, key, title in zip(
            axes[:2], ["rmse", "centered_rmse"], ["Map RMSE (m/s)", "After removing map means (m/s)"]
        ):
            names = ["Bulk", "Spatial", "CNN", "Flow"]
            ax.bar(
                np.arange(4) + 0.36 * (j - 0.5),
                [row[n][key] for n in names],
                0.36,
                color=color,
                label=mode.capitalize(),
            )
            ax.set_xticks(range(4), names)
            ax.set_title(title)
            ax.set_ylim(bottom=0)
        for i, key in enumerate(["raw", "rescaled"]):
            vals = np.array(row["Flow"][key]["per_case"]) * 100
            mid = i + 0.32 * (j - 0.5)
            axes[2].scatter(
                mid + np.linspace(-0.08, 0.08, len(vals)), vals, color=color, s=11, alpha=0.68
            )
            axes[2].hlines(vals.mean(), mid - 0.13, mid + 0.13, color="black", lw=2)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[2].set(
        xticks=[0, 1], xticklabels=["Raw", "Rescaled"], ylim=(0, 102), title="90% coverage per map (%)"
    )
    axes[2].axhline(90, color=".4", ls="--")
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(OUT / "transfer.png", dpi=140)
    plt.close(fig)


def main(folder):
    torch.set_num_threads(2)
    cal = read(folder, "wide", "cal")
    n = inputs(cal).shape[1]
    cnn = Correction(n)
    cnn.load_state_dict(torch.load(folder / "point.pt", weights_only=True))
    cnn.eval()
    flow = Velocity(n)
    state, scale = torch.load(folder / "flow.pt", weights_only=True)
    flow.load_state_dict(state)
    flow.eval()
    calibration = sample(flow, scale, cal, 58)
    scores = abs(cal["target"] - calibration.mean(1)) / calibration.std(1).clip(1.0e-6)
    q = float(np.quantile(scores, 0.9, method="higher"))
    train = read(folder, "wide", "train")
    residual = train["target"] - train["bulk"][:, None, None]
    example = {}
    report = dict(ids=keys("test"), q=q, example=ROWS[keys("test")[0]]["path"])
    for mode in ("wide", "narrow"):
        d = read(folder, mode, "test")
        y = d["target"]
        draws = np.load(folder / "wide_test.npy") if mode == "wide" else sample(flow, scale, d, 124)
        point = predict(cnn, d)
        row = deterministic(d)
        row["CNN"] = describe(y, point)
        row["Flow"] = audit(d, draws, q)
        # Ensemble control using unmodified training residuals around each scalar estimate.
        control = d["bulk"][:, None, None, None] + residual[None]
        row["empirical"] = summarize(d, control)
        row["empirical"]["raw"] = interval(y, *np.quantile(control, [0.05, 0.95], axis=1))
        for name in ["CNN", "Flow"]:
            row[name + "_minus_bulk"] = paired(row[name], row["Bulk"])
        report[mode] = row
        example[mode] = {
            "Reference": y[0],
            "Spatial": d["field"][0],
            "CNN": point[0],
            "Flow mean": draws[0].mean(0),
            "Flow SD": draws[0].std(0),
        }
        print(
            mode,
            [
                (k, round(row[k]["rmse"], 3))
                for k in ["Fixed", "Bulk", "Spatial", "CNN", "Flow", "empirical"]
            ],
        )
    report["narrow_minus_wide"] = {
        k: paired(report["narrow"][k], report["wide"][k]) for k in ["Bulk", "Spatial", "CNN", "Flow"]
    }
    write("transfer.json", report)
    maps(y[0], example)
    plot(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
