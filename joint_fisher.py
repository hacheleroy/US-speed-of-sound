"""Local RF information in speed and timing, before and after transfer."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.linalg import helmert, solve_triangular, eigvalsh
import matplotlib.pyplot as plt
from protected_scores import simulate, D, pack, native, PHANTOMS, OUT, protect
from channel_response import HIDDEN, BANDS

STD = np.r_[0.2, np.full(10, 0.06)]  # microseconds


def design():
    i, j = np.where(~HIDDEN)
    weights = np.column_stack([np.ones(len(i)), helmert(4)[:, i].T, helmert(8)[:, j].T])
    return 2 * np.pi * np.kron(weights.T, BANDS)


def derivative(v, omega):
    a, b = np.split(v, 2, axis=0)
    w = omega.reshape((-1,) + (1,) * (v.ndim - 1))
    return np.concatenate([w * b, -w * a])


def tangent(m):
    # Differentiate the entire Gaussian at z=0 and zero timing offsets.
    mean, c = m.m[:D], m.c[:D, :D]
    j = np.vstack([m.b[:, :D]] + [derivative(mean, w) for w in design()])
    d = np.array([derivative(c, w) for w in design()])
    return c, j, d + d.transpose(0, 2, 1)


def solve(L, x):
    return solve_triangular(L, x, lower=True)


def information(c, j, d):
    L = np.linalg.cholesky(c)
    a = solve(L, j.T)
    f = a.T @ a
    joint = f.copy()
    g = np.array([solve(L, solve(L, u).T).ravel() for u in d])
    joint[-len(d) :, -len(d) :] += 0.5 * g @ g.T
    return f, joint


def eliminate(F, k, n, precision=0):
    b = F[:k, k : k + n]
    return F[:k, :k] - b @ np.linalg.solve(F[k : k + n, k : k + n] + precision, b.T)


def spectrum(t):
    c, j, d = t
    simple, F = information(c, j, d)
    k = len(j) - len(d)
    f = F[:k, :k]
    precision = np.diag(STD**-2)
    efficient = eliminate(simple, k, len(d), precision)
    # Exact integral in the frozen-covariance, linearized-mean control.
    aug = c + (j[k:].T * STD**2) @ j[k:]
    integral = j[:k] @ np.linalg.solve(aug, j[:k].T)
    np.testing.assert_allclose(integral, efficient, atol=1e-8)
    modes = {
        "Common": eliminate(F, k, 1),
        "All": eliminate(F, k, len(d)),
        "Timing prior": eliminate(F, k, len(d), precision),
        "Mean only": eliminate(simple, k, len(d)),
        "Gaussian integral": integral,
    }
    return F, {name: eigvalsh(v, f).tolist() for name, v in modes.items()}


def transport(src, dst):
    # Observation-first triangular transport. Apply AFTER physical delays.
    a = solve_triangular(
        np.linalg.cholesky(src.c).T, np.linalg.cholesky(dst.c).T, lower=False
    ).T
    return a, dst.m - a @ src.m


def unpack(v):
    x = np.zeros((len(v), 4, 8, len(BANDS)), complex)
    for mask, part in [(~HIDDEN, v[:, :D]), (HIDDEN, v[:, D:])]:
        a, b = np.split(part, 2, 1)
        x[:, mask] = (a + 1j * b).reshape(len(x), -1, len(BANDS))
    return x


def mixture(src, n=2048):
    # Missing-information identity, exact sum over a common 21-point prior.
    from channel_response import TAU
    from scipy.special import softmax

    rng = np.random.default_rng(691)
    c, j, _ = tangent(src)
    m = src.m[:D]
    b = src.b[:, :D]
    W = src.lik.precision @ b.T
    f = b @ W
    L = np.linalg.cholesky(c)
    var = []
    for start in range(0, n, 32):
        y = m + rng.normal(size=(32, D)) @ L.T
        z, a = np.split(y, 2, 1)
        shift = TAU[None, :] - rng.choice(TAU, (32, 1))
        v = (z + 1j * a)[:, None] * np.exp(1j * shift[:, :, None] * design()[0])
        u = np.concatenate([v.real, v.imag], 2) - m
        w = softmax(src.lik.logp(u), axis=1)
        score = u @ W
        h = score - (w[:, :, None] * score).sum(1, keepdims=True)
        var.extend(h.transpose(0, 2, 1) @ (w[:, :, None] * h))
    loss = np.array(var)
    fraction = np.einsum("ij,nji->n", np.linalg.inv(f), loss) / len(f)
    return dict(
        n=n,
        retained=eigvalsh(f - loss.mean(0), f).tolist(),
        mean_loss=float(fraction.mean()),
        se=float(fraction.std(ddof=1) / np.sqrt(n)),
    )


def run(root):
    f, _ = simulate(root)
    src = f.model()
    t = tangent(src)
    F, ratios = spectrum(t)
    bank = {k: native(k) for k in PHANTOMS}
    rows = []
    for key, x in bank.items():
        target = pack(np.vstack([v for k, v in bank.items() if k != key]))
        free = f.model(target, 0.9)
        a, b = transport(src, free)
        assert np.all(a[:D, D:] == 0)
        T = a[:D, :D]
        inverses = unpack(solve(a, (pack(x) - b).T).T)
        for tag, m in [
            ("Source", src),
            ("Free", free),
            ("Speed", protect(src, free)),
            ("Joint", src),
        ]:
            if tag == "Joint":
                u = (free.c[:D, :D], t[1] @ T.T, T @ t[2] @ T.T)
                nll = m.score(inverses)[1]["nll"] + np.log(np.diag(a)[D:]).sum() / (
                    (len(a) - D) // 2
                )
            else:
                u = tangent(m)
                nll = m.score(x)[1]["nll"]
            g, r = spectrum(u)
            delta = max(abs(eigvalsh(g, F) - 1))
            if tag == "Joint":
                assert delta < 1e-8
            rows.append(
                dict(
                    key=key,
                    tag=tag,
                    change=float(delta),
                    ratios=r,
                    nll=nll.tolist(),
                    information=g.tolist(),
                )
            )
    for name, v in ratios.items():
        print(name, np.min(v), np.mean(v))
    mc = mixture(src)
    print(mc)
    (OUT / "joint_fisher.json").write_text(
        json.dumps(
            dict(common_mixture=mc, sigma_us=STD.tolist(), folds=rows), allow_nan=False
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    colors = ["#667d9f", "#ba7133", "#976097", "#007964", "#48465e"]
    for (name, v), color in zip(ratios.items(), colors):
        ax[0].plot(np.arange(1, 17), v, "o-", ms=3, label=name, color=color)
    ax[0].set(
        title="Source information retained",
        xlabel="Ordered speed direction",
        ylim=(0.83, 1.01),
    )
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    for i, tag in enumerate(["Source", "Free", "Speed", "Joint"]):
        r = [v for v in rows if v["tag"] == tag]
        print(
            tag,
            max(v["change"] for v in r),
            np.mean([v["ratios"]["All"] for v in r]),
            np.mean([v["nll"] for v in r]),
            [np.mean(v["nll"]) for v in r],
        )
        for a, y, title in zip(
            ax[1:],
            [[v["change"] for v in r], [np.mean(v["nll"]) for v in r]],
            ["Largest relative Fisher shift", "Stanford NLL (nats / entry)"],
        ):
            a.bar(i, np.mean(y), color=colors[i])
            a.scatter(i + np.arange(-1, 2) * 0.12, y, s=12, color="#243147")
            a.set(
                xticks=range(4),
                xticklabels=["Source", "Free", "Speed", "Joint"],
                title=title,
            )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "joint_fisher.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
