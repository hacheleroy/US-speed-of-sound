"""Compare masked RF prediction with the accuracy of inferred layer speeds."""

import json
import numpy as np
import matplotlib.pyplot as plt
from native_math import SPEED, infer, layers, rms
from native_data import UNC, EXTERNAL, DIR
from fine_smc import fit, decode, OUT
from channel_math import regression


def choose(inner):
    j, k = np.unravel_index(inner.mean(0).argmin(), inner.shape[1:])
    return int(j), int(k)


def report(key, draws):
    a = np.load(DIR / (key + "masked.npz"))
    c = a["curves"]
    v, t = c[:, 0, 1:], c[:, 1, 1:]
    idx = v.mean(0).argmin()
    # The held-out windows differ between delay and plane-wave models.
    w = a["waves"]
    angle, ix = choose(w[:, :, 0])
    fixed = w[:, :, 0, 32].mean(0).argmin()
    row = dict(
        average=c[:, 1, 0].mean(),
        fixed=t[:, 32].mean(),
        delay=t[:, idx].mean(),
        delay_speed=SPEED[idx],
        ridge=regression(np.load(DIR / (key + "reg.npy"))),
        wave=w[:, angle, 1, ix].mean(),
        wave_speed=SPEED[ix],
        half_angle=int([15, 30, 45][angle]),
        wave_fixed=w[:, fixed, 1, 32].mean(),
        by_angle=[SPEED[q.argmin()] for q in w[:, :, 0].mean(0)],
        inner_delay_curve=v.mean(0).tolist(),
        outer_delay_curve=t.mean(0).tolist(),
        inner_wave_curves=w[:, :, 0].mean(0).tolist(),
        outer_wave_curves=w[:, :, 1].mean(0).tolist(),
    )
    if key in UNC:
        ref = a["ref"]
        truth = layers(ref)
        row["reference"] = truth.tolist()
        row["reconstruction"] = {}
        for method, x, y in [("Delay", v, t), ("Wave", w[:, angle, 0], w[:, angle, 1])]:
            u, b, ess = infer(-x, draws, 0.5)
            same = np.full((4, 6), SPEED[x.mean(0).argmin()])
            for tag, q, m in [
                ("1540", same * 0 + 1540, same * 0 + 1540),
                ("Scalar", same, same),
                ("Flow", u, b),
                ("Oracle", ref, truth),
            ]:
                j = abs(SPEED - q.flatten()[:, None]).argmin(1)
                diff = m - truth
                row["reconstruction"][method + tag] = dict(
                    layer_rmse=rms(diff),
                    centered_rmse=rms(diff - diff.mean()),
                    nmse=y[np.arange(24), j].mean(),
                    estimate=m.tolist(),
                    ess=ess if tag == "Flow" else None,
                )
    return row


def main():
    rng = np.random.default_rng(535)
    draws = decode(fit(), rng.normal(size=(32768, 24))).reshape(-1, 4, 6) + rng.uniform(
        1380, 1660, (32768, 1, 1)
    )
    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    rows = {k: report(k, draws) for k in UNC + list(EXTERNAL)}
    stats = {
        tag: {
            f: float(np.mean([rows[k][f] for k in keys]))
            for f in ["average", "fixed", "delay", "ridge", "wave_fixed", "wave"]
        }
        for tag, keys in groups.items()
    }
    rec = {}
    for name in rows[UNC[0]]["reconstruction"]:
        rec[name] = {}
        for metric in ["nmse", "layer_rmse", "centered_rmse"]:
            v = np.array([rows[k]["reconstruction"][name][metric] for k in UNC])
            rec[name][metric] = v.mean() if metric == "nmse" else rms(v)
    print(stats, rec, flush=True)
    print(
        [
            (
                k,
                r["delay_speed"],
                r["wave_speed"],
                r["half_angle"],
                r["by_angle"],
                round(r["ridge"], 3),
            )
            for k, r in rows.items()
        ]
    )
    (OUT / "masked.json").write_text(
        json.dumps(dict(groups=stats, unc=rec, files=rows), allow_nan=False, indent=2)
        + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.9), layout="constrained")
    colors = ["#405677", "#d3833f", "#008477", "#83518b"]
    for i, (field, tag) in enumerate(
        zip(["average", "delay", "ridge"], ["No shift", "Delay fit", "Ridge"])
    ):
        ax[0].bar(
            np.arange(3) + 0.24 * (i - 1),
            [r[field] for r in stats.values()],
            0.23,
            label=tag,
            color=colors[i],
        )
    ax[0].set_xticks(range(3), groups)
    ax[0].axhline(1, color=".25", ls=":")
    ax[0].set_ylim(0, 1.62)
    ax[0].legend(frameon=False, fontsize=8, ncol=3, handlelength=0.9, columnspacing=0.8)
    ax[0].set_title("A   Held-out RF error (NMSE)")
    for i, angle in enumerate([15, 30, 45]):
        y = np.mean([rows[k]["inner_wave_curves"][i] for k in UNC], axis=0)
        ax[1].plot(SPEED, y, label=f"±{angle}°", color=colors[i])
        ax[1].scatter(SPEED[y.argmin()], y.min(), color=colors[i], s=25)
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_xlabel("Trial speed (m/s)")
    ax[1].set_title("B   UNC validation NMSE")
    for i, tag in enumerate(["1540", "Scalar", "Flow"]):
        ax[2].bar(
            np.arange(2) + 0.24 * (i - 1),
            [rec[m + tag]["layer_rmse"] for m in ["Delay", "Wave"]],
            0.23,
            label=tag,
            color=colors[i],
        )
    ax[2].set_xticks([0, 1], ["Delay", "Wave field"])
    ax[2].set_title("C   UNC layer RMSE (m/s)")
    ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.2)
    ax[2].legend(frameon=False, fontsize=8, ncol=3, handlelength=0.9)
    for a in ax:
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "masked.png", dpi=170)


if __name__ == "__main__":
    main()
