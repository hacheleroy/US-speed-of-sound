"""Separate the information in an empirical depth profile from echo information."""

from pathlib import Path
import numpy as np
import json
import matplotlib.pyplot as plt
from fine_smc import fit, decode, reference, design, cn, SIGMA, infer, OUT
from fine_report import rms
from unc_maps import FILES, HOLDOUT


def prior(train, net):
    depth = train.reshape(-1, 4, 6).mean((0, 2)).repeat(6)
    samples = decode(net, np.random.default_rng(721).normal(size=(2048, 24)))
    return net, depth, rms(train - depth) / rms(samples)


def compare(truth, p, depth):
    shuffled = np.roll(p, 1, axis=0)
    e = lambda v: np.mean((v - truth) ** 2, axis=1)
    ix = np.random.default_rng(440).integers(len(p), size=(4000, len(p)))
    score = lambda v: np.sqrt(e(v)[ix].mean(1))

    def interval(v):
        return np.quantile(score(p) - score(v), [0.025, 0.975]).tolist()

    return dict(
        matched=rms(p - truth),
        shuffled=rms(shuffled - truth),
        vs_mean95=interval(depth),
        vs_shuffled95=interval(shuffled),
        per_map=np.sqrt(e(p)).tolist(),
    )


def main():
    read = lambda names: np.stack(
        [reference(np.load(Path("unc_cache") / (k + ".npy"))) for k in names]
    )
    net, mu, k = prior(read(FILES), fit())
    truth = read(HOLDOUT)
    g = np.random.default_rng(8821)
    A = design(truth, g.normal(size=12))
    y = (A @ cn(g, (12, 14, 1))).squeeze(-1) + SIGMA * cn(g, (12, 24))
    report = dict(
        files=list(HOLDOUT),
        profile=mu[::6].tolist(),
        scale=k,
        flat=rms(truth),
        mean_only=rms(truth - mu),
    )
    pred = {}
    for name, model, smc in [
        ("Base", net, True),
        ("IS", (net, mu, k), False),
        ("SMC", (net, mu, k), True),
    ]:
        a = np.array(
            [
                [infer(model, obs, 18000 + 2 * i + j, smc)[0] for j in range(2)]
                for i, obs in enumerate(y)
            ]
        )
        pred[name] = a.mean(1)
        report[name] = dict(
            **compare(truth, pred[name], mu), replica=rms(a[:, 0] - a[:, 1])
        )
        print(name, report[name], flush=True)
    (OUT / "depth.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for v in truth:
        ax[0].plot(v.reshape(4, 6).mean(1), np.arange(4), color="#9bb3cb", lw=1.2)
    ax[0].plot(mu[::6], np.arange(4), "-o", color="#17395a", label="Training mean")
    ax[0].set_yticks(range(4), ["Shallow", "2", "3", "Deep"])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Row mean contrast (m/s)")
    ax[0].legend(frameon=False)
    ax[0].set_title("A   Twelve additional UNC patterns")
    for i, key in enumerate(["matched", "shuffled"]):
        bars = ax[1].bar(
            np.arange(3) + 0.34 * (i - 0.5),
            [report[t][key] for t in pred],
            0.34,
            color=["#08766b", "#c8823f"][i],
            label=key.title(),
        )
        ax[1].bar_label(bars, fmt="%.1f")
    ax[1].axhline(report["mean_only"], ls=":", color="k", label="Mean only")
    ax[1].set_xticks(range(3), ["Base SMC", "Profile + IS", "Profile + SMC"])
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.24)
    ax[1].legend(ncol=3, fontsize=8, frameon=False)
    ax[1].set_title("B   Map RMSE (m/s)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "depth.png", dpi=175)


if __name__ == "__main__":
    main()
