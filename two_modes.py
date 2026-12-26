"""Two continuous contrasts with marginalized reflectors and three timing hypotheses."""

import json
import numpy as np
from scipy.special import softmax, logsumexp
import matplotlib.pyplot as plt
from continuous_echo import OUT, design, cn, SIGMA
from contrast_control import PATTERN

BASIS = np.array([PATTERN, [1, 1, 1, -1, -1, -1]])
SLOPES = np.arange(-1, 2)


def state(ab, slope):
    return np.column_stack(
        (ab @ BASIS, np.zeros(len(ab)), np.broadcast_to(slope, len(ab)))
    )


def data(seed=681, n=48):
    g = np.random.default_rng(seed)
    ab = g.normal(size=(n, 2))
    j = g.integers(3, size=n)
    rho = cn(g, (n, 14))
    y = (design(state(ab, SLOPES[j])) @ rho[..., None])[..., 0] + SIGMA * cn(g, (n, 24))
    return y, ab, j


def evidence(y, ab, slope):
    a = design(state(ab, slope))
    ah = a.conj().transpose(0, 2, 1)
    K = ah @ a / SIGMA**2 + np.eye(a.shape[-1])
    z = ah @ y.T / SIGMA**2
    return (z.conj() * np.linalg.solve(K, z)).sum(1).real - np.linalg.slogdet(K)[1][
        :, None
    ]


def solve(y, j, n, one=False):
    axis = np.linspace(-4, 4, n)
    ab = np.stack(np.meshgrid(axis, [0] if one else axis), -1).reshape(-1, 2)
    prior = -0.5 * (ab**2).sum(1) - np.log(2) * (abs(ab) == 4).sum(1)
    z = []
    means = []
    second = []
    for slope in SLOPES:
        ll = (
            np.concatenate(
                [
                    evidence(y, block, slope)
                    for block in np.array_split(ab, (len(ab) + 383) // 384)
                ]
            ).T
            + prior
        )
        z.append(logsumexp(ll, axis=1))
        w = softmax(ll, axis=1)
        means.append(w @ ab)
        second.append(w @ np.square(ab))
    prob = softmax(np.stack(z, 1), axis=1)
    mu = np.stack(means, 1)
    blend = lambda a: (prob[..., None] * a).sum(1)
    mean = blend(mu)
    sd = np.sqrt(np.maximum(0, blend(np.stack(second, 1)) - mean**2))
    return (
        {"fixed": mu[:, 1], "oracle": mu[np.arange(len(y)), j], "mixture": mean},
        prob,
        sd,
    )


def err(a, b):
    return np.mean((22 * (a - b) @ BASIS) ** 2, axis=-1)


def main():
    y, ab, j = data()
    coarse, _, _ = solve(y, j, 161)
    fine, p, sd = solve(y, j, 321)
    one, _, _ = solve(y, j, 641, True)
    means = {"one mode": one["mixture"], **fine}
    loss = {key: err(val, ab) for key, val in means.items()}
    rms = lambda v: float(np.sqrt(v.mean()))
    ix = np.random.default_rng(692).integers(len(y), size=(4000, len(y)))
    delta = lambda key: np.sqrt(loss["mixture"][ix].mean(1)) - np.sqrt(
        loss[key][ix].mean(1)
    )
    out = dict(
        cases=len(y),
        map_rmse={k: rms(v) for k, v in loss.items()},
        zero_contrast_rmse=rms(err(0, ab)),
        refinement={k: rms(err(coarse[k], fine[k])) for k in fine},
        paired_delta_95={
            k: np.quantile(delta(k), [0.025, 0.975]).tolist()
            for k in ["fixed", "one mode"]
        },
        timing_accuracy=float((j == p.argmax(1)).mean()),
        timing_brier=float(np.square(p - np.eye(3)[j]).sum(1).mean()),
        posterior_sd_ms=(22 * sd.mean(0)).tolist(),
        coefficient_rmse=(
            22 * np.sqrt(np.mean((fine["mixture"] - ab) ** 2, axis=0))
        ).tolist(),
    )
    print(out)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "modes.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    heights = list(out["map_rmse"].values())
    bars = ax[0].bar(
        ["One\nmode", "Zero\nslope", "Known\nslope", "Inferred\nslope"],
        heights,
        color=["#a6b0bd", "#bd7044", "#405778", "#117c75"],
    )
    ax[0].bar_label(bars, fmt="%.2f")
    ax[0].set(
        ylim=(0, max(heights) * 1.2),
        ylabel="Map RMSE (m/s)",
        title="A   Paired reconstructions",
    )
    for r, title in enumerate(["B   Lateral contrast", "C   Layer contrast"]):
        aa = ax[r + 1]
        aa.plot([-66, 66], [-66, 66], ":", color=".4")
        aa.errorbar(
            22 * ab[:, r],
            22 * fine["mixture"][:, r],
            yerr=22 * sd[:, r],
            fmt="o",
            ms=3,
            color="#117c75",
            ecolor="#83b9b5",
        )
        aa.set(
            title=title,
            xlabel="True amplitude (m/s)",
            ylabel="Posterior mean ± SD (m/s)",
        )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "modes.png", dpi=150)


if __name__ == "__main__":
    main()
