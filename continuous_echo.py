"""Sequential tempering of continuous sound speed and delay after integrating reflectivity."""

from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from joint_echo import (
    POINTS,
    HELD,
    SIGMA,
    cn,
    centered,
    rms,
    lengths,
    layout,
    operator,
    posterior,
    MAPS,
)

OUT = Path("results/continuous")
PAIRS, FREQ = layout("spread")
UNSEEN = np.array([4.5, 5.5])
D = lengths(PAIRS, POINTS)
H = lengths(HELD, POINTS)
NMAP = 20

N = 384 if "--pilot" in sys.argv else 1024


def design(u, held=False):
    # Standard normal latents. Two-way delay in microseconds on the aperture midpoint.
    pairs, f, d = (HELD, UNSEEN, H) if held else (PAIRS, FREQ, D)
    speed = 1540 + 22 * u[:, :6]
    time = (1000 / speed) @ d.reshape(-1, 6).T
    time = time.reshape(len(u), *d.shape[:-1])
    if u.shape[1] == 8:
        time += 0.020 * (
            u[:, 6, None, None]
            + u[:, 7, None, None] * pairs.mean(1)[None, :, None] / 11
        )
    phase = -2j * np.pi * time[:, :, None, :] * f[None, None, :, None]
    return np.exp(phase.reshape(len(u), -1, len(POINTS))) / np.sqrt(len(POINTS))


def collapse(a, y):
    # Woodbury form, keeping every term that depends on the propagation operator.
    ah = a.conj().transpose(0, 2, 1)
    k = ah @ a / SIGMA**2 + np.eye(len(POINTS))
    z = ah @ y / SIGMA**2
    mean = np.linalg.solve(k, z[..., None])[..., 0]
    return (z.conj() * mean).sum(-1).real - np.linalg.slogdet(k)[1], mean


def smc(y, dim, seed, n=N):
    g = np.random.default_rng(seed)
    u = g.normal(size=(n, dim))
    logp, _ = collapse(design(u), y)
    beta = 0.0
    acceptance = []
    while beta < 1:
        lo, hi = beta, 1.0
        for _ in range(18):
            b = (lo + hi) / 2
            w = softmax((b - beta) * logp)
            if 1 / (w @ w) < 0.65 * n:
                hi = b
            else:
                lo = b
        b = 1 if hi == 1 else lo
        w = softmax((b - beta) * logp)
        idx = np.searchsorted(w.cumsum(), (g.random() + np.arange(n)) / n)
        # Randomize order to avoid retaining adjacent copies from the last stage.
        idx = g.permutation(idx)
        u, logp = u[idx], logp[idx]
        beta = b
        for scale in (0.35, 0.12, 0.045):
            v = np.sqrt(1 - scale**2) * u + scale * g.normal(size=u.shape)
            l, _ = collapse(design(v), y)
            keep = np.log(g.random(n)) < beta * (l - logp)
            u[keep], logp[keep] = v[keep], l[keep]
            acceptance.append(keep.mean())
    _, rho = collapse(design(u), y)
    pred = (design(u, True) @ rho[..., None]).mean(0)[:, 0]
    return (
        1540 + 22 * u[:, :6],
        rho.mean(0),
        pred,
        np.mean(acceptance),
        len(acceptance) // 3,
    )


def metrics(truth, rho, h, c, r, p):
    per = (centered(c) - centered(truth)) ** 2
    return dict(
        contrast=float(rms(np.sqrt(per))),
        speed=float(rms(c - truth)),
        reflectivity=float(rms(r - rho) / rms(rho)),
        unseen=float(rms(p - h) / rms(h)),
        scene_mse=per.mean(1).tolist(),
    )


def trial(u, rho, noise, mode):
    truth = 1540 + 22 * u[:, :6]
    x = u if mode == "delay" else u[:, :6]
    a, b = design(x), design(x, True)
    y = (a @ rho[..., None])[..., 0] + noise
    h = (b @ rho[..., None])[..., 0]
    w, r, p = posterior(operator(MAPS, PAIRS, FREQ), y, operator(MAPS, HELD, UNSEEN))
    result = dict(
        flat=float(rms(centered(truth))), grid=metrics(truth, rho, h, w @ MAPS, r, p)
    )
    for dim, name in [(6, "fixed"), (8, "uncertain")]:
        runs = []
        for seed in [85100, 90300]:
            res = [smc(z, dim, seed + i) for i, z in enumerate(y)]
            c, r, p, acc, stages = map(np.array, zip(*res))
            runs.append((c, r, p))
            print(
                mode,
                name,
                seed,
                round(rms(centered(c.mean(1)) - centered(truth)), 2),
                acc.mean(),
                stages.mean(),
                flush=True,
            )
        c = np.concatenate([v[0] for v in runs], 1)
        r, p = [np.mean([v[j] for v in runs], 0) for j in [1, 2]]
        row = metrics(truth, rho, h, c.mean(1), r, p)
        low, high = np.quantile(c, [0.05, 0.95], axis=1)
        row.update(
            coverage=float(((truth >= low) & (truth <= high)).mean()),
            width=float((high - low).mean()),
            replica_rms=float(rms(runs[0][0].mean(1) - runs[1][0].mean(1))),
        )
        result[name] = row
    idx = np.random.default_rng(974).integers(len(x), size=(4000, len(x)))

    def boot(m):
        return np.sqrt(np.array(result[m]["scene_mse"])[idx].mean(1))

    result["paired_delta_95"] = np.quantile(
        boot("uncertain") - boot("fixed"), [0.025, 0.975]
    ).tolist()
    return result


def plot(s):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for j, key in enumerate(["contrast", "reflectivity", "unseen"]):
        for i, (name, col) in enumerate(
            zip(["grid", "fixed", "uncertain"], ["#979ca5", "#c85d33", "#137771"])
        ):
            ax[j].bar(
                np.arange(2) + 0.23 * (i - 1),
                [s[m][name][key] for m in ["aligned", "delay"]],
                0.22,
                color=col,
                label=["Discrete", "Continuous", "With delay"][i],
            )
        ax[j].set(
            xticks=[0, 1],
            xticklabels=["Aligned", "Delay errors"],
            ylabel=["Centred RMSE (m/s)", "Relative error", "Relative error"][j],
            title=["A   Speed", "B   Reflectivity", "C   Unseen IQ"][j],
        )
        ax[j].spines[["top", "right"]].set_visible(False)
    ax[0].axhline(s["delay"]["flat"], ls=":", color=".2", label="Flat")
    ax[0].set_ylim(top=ax[0].get_ylim()[1] * 1.4)
    ax[0].legend(fontsize=8, ncol=2)
    fig.savefig(OUT / "continuous.png", dpi=150)


def main():
    g = np.random.default_rng(2627)
    u = g.normal(size=(NMAP, 8))
    rho = cn(g, (NMAP, len(POINTS)))
    noise = SIGMA * cn(g, (NMAP, 24))
    result = {"particles": N, "maps": NMAP, "seed": 2627}
    OUT.mkdir(exist_ok=True, parents=True)
    for mode in ["aligned", "delay"]:
        result[mode] = trial(u, rho, noise, mode)
        (OUT / ("pilot.json" if N == 384 else "metrics.json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    if N != 384:
        plot(result)


if __name__ == "__main__":
    main()
