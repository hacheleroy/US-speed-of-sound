"""Case-level diagnostics without refitting the learned models."""

from pathlib import Path
import json
import sys
import matplotlib.pyplot as plt
import numpy as np
from .data import ROWS, OUT
from .metrics import describe, keys, read, write


def main(folder):
    report = json.loads((OUT / "transfer.json").read_text())
    test = read(folder, "wide", "test")
    train = read(folder, "wide", "train")
    affine = np.polyfit(train["bulk"], train["target"].mean((1, 2)), 1)
    y = test["target"]
    draws = np.load(folder / "wide_test.npy")
    worst = int(np.argmax(report["wide"]["Flow"]["per_map_rmse"]))
    name = lambda j: Path(ROWS[keys("test")[j]]["path"]).stem[-4:]
    summary = dict(worst_flow_case=name(worst), affine_fit=affine.tolist(), wide={}, narrow={})
    for mode in ("wide", "narrow"):
        d = read(folder, mode, "test")
        s = summary[mode]
        s["affine_bulk"] = describe(y, np.polyval(affine, d["bulk"])[:, None, None])
        for method in ("Bulk", "CNN", "Flow"):
            vals = report[mode][method]["per_map_rmse"]
            s[method] = dict(
                worst_case_rmse=vals[worst],
                excluding_wide_flow_outlier=float(np.sqrt(np.mean(np.delete(np.square(vals), worst)))),
            )
    write("diagnostics.json", summary)
    fig, axes = plt.subplots(
        2, 5, figsize=(12, 5.25), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.35]}
    )
    for k, j in enumerate((0, worst)):
        base = y[j].mean()
        for i, (title, field) in enumerate(
            zip(
                ["Reference", "Draw 1", "Draw 2", "Flow mean"],
                [y[j], draws[j, 0], draws[j, 1], draws[j].mean(0)],
            )
        ):
            ax = axes[k, i]
            im = ax.imshow(
                field, extent=(-18, 18, 40.66, -0.29), cmap="viridis", vmin=base - 50, vmax=base + 50
            )
            if not k:
                ax.set_title(title)
            if k:
                ax.set_xlabel("x (mm)")
            if i == 0:
                ax.set_ylabel(f"{name(j)}   Depth (mm)")
            else:
                ax.set_yticks([])
        fig.colorbar(im, ax=axes[k, :4], label="m/s", shrink=0.8, extend="both")
        ax = axes[k, 4]
        speed = draws[j].mean((1, 2))
        ax.hist(speed, bins=12, color="#18717b")
        ax.axvline(base, color="#b34e28", lw=2, label="Reference")
        ax.set(xlabel="Mean speed (m/s)", ylabel="Draws")
        if not k:
            ax.set_title("Map average")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(OUT / "draws.png", dpi=140)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
