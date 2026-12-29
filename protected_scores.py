"""Protect the learned fixed-delay speed score during unlabeled RF adaptation."""

import sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from speed_likelihood import (
    generate,
    fields,
    N,
    TRAIN,
    TEST,
    OUT,
    pack,
    D,
    Forward,
    Density,
    rotate,
    noisy,
    native,
    PHANTOMS,
)


def score_map(model):
    return model.lik.precision @ model.b[:, :D].T


def fisher(model):
    return model.b[:, :D] @ score_map(model)


def protect(base, adapted):
    # For RF row x, xW contains the source Gaussian sufficient statistic.
    W = np.zeros_like(base.b.T)
    W[:D] = score_map(base)
    P = np.eye(len(W)) - W @ np.linalg.solve(W.T @ base.c @ W, W.T @ base.c)
    m = base.m + (adapted.m - base.m) @ P
    c = base.c + P.T @ (adapted.c - base.c) @ P
    return Density(m, base.b, (c + c.T) * 0.5)


def freeze_observed(base, adapted):
    # Keep p(observed | z, delay), borrow p(hidden | observed, z, delay).
    c = adapted.c
    A = adapted.lik.precision @ c[:D, D:]
    residual = c[D:, D:] - c[D:, :D] @ A
    obs = base.c[:D, :D]
    cross = obs @ A
    full = np.block([[obs, cross], [cross.T, residual + A.T @ cross]])
    m = np.r_[base.m[:D], adapted.m[D:] + (base.m[:D] - adapted.m[:D]) @ A]
    return Density(m, base.b, (full + full.T) * 0.5)


def fixed_mean(model, x):
    return (pack(x)[:, :D] - model.m[:D]) @ model.speed


def simulate(root):
    raw = generate(root, True)
    u = raw[1:, 1:] - raw[0, 0]
    y = fields().reshape(N, -1)
    rng = np.random.default_rng(650)

    def split(sl, k, seed):
        a = np.tile(u[sl].reshape(-1, 4, 8, 12), (k, 1, 1, 1))
        d = rng.uniform(-0.45, 0.45, len(a))
        return (
            noisy(a, d, rng.uniform(5, 30, len(a)), seed, True),
            np.tile(np.repeat(y[sl], 2, 0), (k, 1)),
            d,
        )

    x, b, d = split(slice(0, TRAIN), 3, 651)
    split(slice(TRAIN, TEST), 1, 652)
    return Forward(pack(rotate(x, d)), b), split(slice(TEST, None), 1, 653)


def run(root):
    f, (test, q, dt) = simulate(root)
    base = f.model()
    bank = {k: native(k) for k in PHANTOMS}
    fixed = rotate(test, dt)
    z0 = base.score(test)[0]
    rows = []
    rms = lambda a: np.sqrt((a**2).mean(1))
    for key, x in bank.items():
        target = pack(np.vstack([v for k, v in bank.items() if k != key]))
        for w in [0.0, 0.5, 0.9, 1.0]:
            naive = f.model(target, w)
            for tag, m in [
                ("Free", naive),
                ("Protected", protect(base, naive)),
                ("Frozen", freeze_observed(base, naive)),
            ]:
                shift = np.linalg.norm(fisher(m) - fisher(base)) / np.linalg.norm(
                    fisher(base)
                )
                known = fixed_mean(m, fixed)
                if tag != "Free":
                    np.testing.assert_allclose(
                        known, fixed_mean(base, fixed), atol=1.0e-8
                    )
                    assert shift < 1.0e-8
                z, t = m.score(test, f.encode(q))
                if tag == "Frozen":
                    np.testing.assert_allclose(z, z0, atol=1.0e-8)
                _, e = m.score(x)
                scores = dict(
                    known=rms(f.decode(known) - q),
                    unknown=rms(f.decode(z) - q),
                    win=t["logratio"] > 0,
                    **e
                )
                rows.append(
                    dict(
                        key=key,
                        w=w,
                        tag=tag,
                        shift=float(shift),
                        **{k: v.tolist() for k, v in scores.items()}
                    )
                )
    (OUT / "protected_scores.json").write_text(json.dumps(rows, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for tag, c in zip(
        ["Free", "Protected", "Frozen"], ["#b97a3b", "#007964", "#7d79ae"]
    ):
        grid = [0.0, 0.5, 0.9, 1.0]
        means = []
        for w in grid:
            part = [r for r in rows if r["tag"] == tag and r["w"] == w]
            mean = {
                k: float(np.mean([r[k] for r in part]))
                for k in ["known", "unknown", "win", "nmse", "nll", "shift"]
            }
            means.append(mean)
            print(tag, w, {k: round(v, 5) for k, v in mean.items()}, flush=True)
        for a, k, title in zip(
            ax,
            ["known", "unknown", "nmse"],
            ["Known delay (m/s)", "Unknown delay (m/s)", "Stanford masked RF NMSE"],
        ):
            a.plot(
                grid,
                [m[k] for m in means],
                marker="o",
                label=tag,
                color=c,
                ls="--" if tag == "Frozen" else "-",
            )
            a.set(
                xlabel="Experimental weight",
                title=title,
                xticks=[0, 0.25, 0.5, 0.75, 1],
            )
            a.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(1, ls="--", color=".45")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "protected_scores.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
