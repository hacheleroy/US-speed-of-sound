"""Exploratory particle-count control on the same scenes and evaluation budget."""

import json
import numpy as np
import matplotlib.pyplot as plt
from tempered_maps import OUT, temper, maps, observe, metrics


def main():
    report = json.loads((OUT / "tempered.json").read_text())
    g = np.random.default_rng(81)
    v = np.vstack([maps(g, 96), maps(g, 96, True)])
    y = observe(g, v)
    ids = report["cases"]
    out = []
    counts = []
    for seed in [433, 722]:
        arr = []
        for i, obs in enumerate(y[ids]):
            val, count, _ = temper(obs, seed * 100 + i, n=4096, wide=True)
            arr.append(val)
            counts.append(count)
            if i % 8 == 7:
                print(seed, i + 1, flush=True)
        out.append(tuple(map(np.stack, zip(*arr))))
    rows = {}
    for key, j in [
        ("Inclusions", slice(0, 16)),
        ("Interfaces", slice(16, 32)),
        ("Combined", slice(None)),
    ]:
        rows[key] = metrics([tuple(a[j] for a in b) for b in out], v[ids][j])[0]
    extra = dict(median_surviving_ancestors=float(np.median(counts)), scores=rows)
    print(extra, flush=True)
    (OUT / "wide.json").write_text(json.dumps(extra, indent=2, allow_nan=False) + "\n")
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.55), layout="constrained")
    names = ["Inclusions", "Interfaces"]
    for axis, key, title in zip(
        ax,
        ["rmse", "replica", "delay_tv"],
        ["A   Map RMSE (m/s)", "B   Replica RMS (m/s)", "C   Delay total variation"],
    ):
        for i, (tag, label, c) in enumerate(
            [
                ("Prior", "Prior bank", "#435e82"),
                ("Tempered", "512 particles", "#bc6639"),
                ("Wide", "4,096 particles", "#087971"),
            ]
        ):
            a = [
                (rows[k] if tag == "Wide" else report["scores"][k][tag])[key]
                for k in names
            ]
            axis.bar(np.arange(2) + 0.25 * (i - 1), a, 0.24, label=label, color=c)
        axis.set_xticks(np.arange(2), names)
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False
    )
    fig.savefig(OUT / "allocation.png", dpi=150)


if __name__ == "__main__":
    main()
