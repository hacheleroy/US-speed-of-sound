"""Replot stored scores and one prespecified test example."""

import json, sys
import matplotlib.pyplot as plt
import numpy as np
from .study import OUT, Path, BUDGET
from .data import ids

colors = ["#147673", "#c55829", "#4e609e", "#576579"]


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def main(folder):
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    d = read("representations")
    a = d["scores"]
    b = read("controls")["scores"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.55), layout="constrained")
    keys = [
        "iq",
        "phase",
        "focus",
        "distortion",
        "diagonal",
        "phase_scrambled",
        "permuted",
    ]
    labels = [
        "IQ blocks",
        "Phase (30 Tx)",
        "Focused band",
        "Distortion",
        "Diagonal only",
        "Phase shuffled",
        "Cases shifted",
    ]
    m = a | b
    ax = axs[0]
    ax.barh(
        labels, [m[k]["rmse"] for k in keys], color=[colors[0]] * 4 + [colors[1]] * 3
    )
    ax.axvline(a["flat"]["rmse"], color="k", ls="--", label="Uniform map")
    ax.invert_yaxis()
    ax.set(xlabel="Centred RMSE (m/s)", title="A   Local error", xlim=(0, 14))
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.08))
    ax = axs[1]
    xx = np.arange(3)
    for k, c in zip(["flat", "iq", "focus", "distortion"], colors):
        ax.plot(xx, m[k]["band_contributions"], "o-", label=k.capitalize(), c=c)
    ax.set_xticks(xx, ["(0, 3]", "(3, 8]", ">8"])
    ax.set(
        title="B   Error by spatial frequency",
        xlabel="Cycles per field of view",
        ylabel="RMSE contribution (m/s)",
        ylim=(0, 10),
    )
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    ax = axs[2]
    ax.plot(
        range(6),
        [b["tx" + str(n)]["rmse"] for n in BUDGET],
        "o-",
        color=colors[0],
        label="Fixed model",
    )
    ax.axhline(a["flat"]["rmse"], ls="--", color="k", label="Uniform map")
    ax.set_xticks(range(6), BUDGET)
    ax.set(
        title="C   Reduced aperture",
        xlabel="Transmit events",
        ylabel="Centred RMSE (m/s)",
    )
    ax.legend(fontsize=8)
    fig.savefig(OUT / "controls.png", dpi=145)
    plt.close(fig)
    data = np.load(folder / "maps.npz")
    r = np.load(folder / ("r-" + ids("test")[0] + ".npz"))["r"]
    fig, axs = plt.subplots(1, 5, figsize=(12, 3.1), layout="constrained")
    rr = abs(r.mean(-1)).mean(1)
    axs[0].imshow(
        20 * np.log10(rr / rr.max() + 1.0e-7),
        vmin=-45,
        vmax=0,
        aspect="auto",
        cmap="gray",
        extent=[-0.75, 0.75, 40.65, -0.29],
    )
    axs[0].set(
        title="Focused echoes",
        ylabel="Depth (mm)",
        xlabel="Offset (mm)",
        xticks=[-0.6, 0, 0.6],
    )
    for ax, key, title in zip(
        axs[1:],
        ["y", "iq", "focus", "distortion"],
        ["Reference", "IQ blocks", "Focused band", "Distortion"],
    ):
        im = ax.imshow(
            data[key][0],
            vmin=-25,
            vmax=25,
            cmap="RdBu_r",
            extent=[-18, 18, 40.65, -0.29],
            aspect="auto",
            interpolation="nearest",
        )
        ax.set(title=title, xlabel="Lateral (mm)", yticks=[])
    fig.colorbar(
        im, ax=axs[1:], label="Local contrast (m/s)", shrink=0.86, extend="both"
    )
    fig.savefig(OUT / "fields.png", dpi=145)
    plt.close(fig)
    g = read("generative")["budgets"]
    p = read("active")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.65), layout="constrained")
    for name, label, color in zip(
        ["cnn", "flow", "diffusion"], ["CNN", "Flow", "Diffusion"], colors
    ):
        for j, metric in enumerate(["rmse", "coverage90"]):
            if name == "cnn" and j:
                continue
            axs[j].plot(
                range(6),
                [g[str(n)][name][metric] * (100 if j else 1) for n in BUDGET],
                "o-",
                label=label,
                c=color,
            )
    for j in [0, 1]:
        axs[j].set_xticks(range(6), BUDGET)
        axs[j].set_xlabel("Transmit events")
        axs[j].legend(fontsize=8)
    axs[0].set(title="A   Speed maps", ylabel="RMSE (m/s)")
    axs[1].axhline(90, ls="--", color="k")
    axs[1].set(
        title="B   Nominal 90% intervals", ylabel="Pixel coverage (%)", ylim=(65, 95)
    )
    ax = axs[2]
    for j, key in enumerate(["uniform", "random"]):
        z = p["centered_paired"][key]
        lo, hi = z["interval95"]
        ax.plot([lo, hi], [j, j], lw=3, c=colors[j])
        ax.scatter(z["delta"], j, c=colors[j], s=64)
    ax.axvline(0, color="k", ls="--")
    ax.set(
        yticks=[0, 1],
        yticklabels=["Uniform", "Random"],
        ylim=(-0.65, 1.65),
        xlabel="Active minus reference (m/s)",
        title="C   Local error at 12 Tx",
    )
    fig.savefig(OUT / "policies.png", dpi=145)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
