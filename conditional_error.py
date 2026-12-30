"""Estimate conditional RF discrepancy in a paired full-wave inverse."""

import json, sys, tempfile
from pathlib import Path
import numpy as np
from paired_posterior import (
    paired,
    paired_cache,
    calibration,
    calibration_cache,
    pack,
    rotate,
    TAU,
    D,
    OUT,
    TRAIN,
    LAYOUTS,
    coords,
    weights,
    fields,
    learn,
    compile_solver,
    pulse,
    generate,
    simulate_all,
    expansion,
    Posterior,
    Gaussian,
    stress,
    correlation,
    joint,
    draw,
    score,
    summarize,
)
from joint_array import local, maps, ROI, STEP
from channel_response import noisy


def scenarios():
    rng = np.random.default_rng(770)
    for i in [*range(96, 160), *range(180, 192)]:
        split = "train" if i < 144 else "cal" if i < 160 else "test"
        name = (
            TRAIN[(i - 96) % 4]
            if split == "train"
            else "Linear" if split == "cal" else "Unseen"
        )
        j = int(rng.integers(8)) if split != "test" else 8 + i % 6
        amp = float(rng.uniform(8, 95))
        yield split, i, name, j, amp


def cache(root):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)
        for split, i, name, j, amp in scenarios():
            path = root / f"pair77_{i}.npy"
            if not path.exists():
                np.save(
                    path,
                    np.stack(
                        [
                            pulse(solver, j, name, s * amp / 60, background=i)
                            for s in [-1, 1]
                        ]
                    ),
                )
            if i % 8 == 0:
                print(split, i, flush=True)


from scipy.special import softmax
from scipy.linalg import solve_triangular
from paired_posterior import conditional
import matplotlib.pyplot as plt


def extra(root, split, name):
    entries = [r for r in scenarios() if (r[0], r[2]) == (split, name)]
    base = np.load(
        root / ("map62_1_-1.npy" if name == "Linear" else f"rf72_{name}_-1.npy")
    )[0]
    raw = np.stack([np.load(root / f"pair77_{i}.npy") for _, i, _, _, _ in entries])
    x, z, _ = maps(STEP, 75200)
    delta = 2 * np.repeat(
        np.stack([local(x, z, j)[ROI].ravel() for _, _, _, j, _ in entries]), 2, 0
    )
    truth = np.repeat([a for _, _, _, _, a in entries], 2)
    seed = 7700 + entries[0][1]
    rng = np.random.default_rng(seed)
    d = rng.uniform(-0.45, 0.45, len(truth))
    snr = rng.uniform(5, 30, len(truth))
    xs = [
        noisy((raw[:, i, 1:] - base).reshape(-1, 4, 8, 12), d, snr, seed + 1, True)
        for i in [0, 1]
    ]
    return (xs, d, delta), truth


def operator_parts(op):
    # Project whitened RF onto the 16-dimensional response subspace.
    L = np.linalg.cholesky(op.c[:D, :D])
    b = solve_triangular(L, op.b[:, :D].T, lower=True)
    U, s, V = np.linalg.svd(b, full_matrices=False)
    Q = U @ V
    return L, Q, b.T @ Q


def reduce_rf(op, xs, delays):
    L, Q, A = operator_parts(op)
    u, v = [np.stack([pack(rotate(x, d))[:, :D] for d in delays], axis=1) for x in xs]
    r = solve_triangular(L, (v - u).reshape(-1, D).T, lower=True).T.reshape(v.shape)
    y = r @ Q
    orth = r - y @ Q.T
    h = np.log(np.mean(orth**2, axis=-1).clip(1e-10))
    return y, h, A, (u + v) / 2 - op.m[:D]


def fit(root, f, model):
    xx = []
    yy = []
    hh = []
    for name in TRAIN:
        (xs, d, delta), truth = extra(root, "train", name)
        y, h, A, _ = reduce_rf(model(name), xs, [d])
        xx.append(f.encode(f.offset + delta * truth[:, None] / 60) @ A)
        yy.append(y[:, 0])
        hh.append(h[:, 0])
    x, y, h = map(np.concatenate, [xx, yy, hh])
    # Sign reversal equivariance, zero offset. Learn scalar error slope,
    # residual shape and a positive conditional scale with log-linear link.
    gain = float((x * y).sum() / (x * x).sum())
    e = y - gain * x
    energy = np.mean(e**2, 1)
    center = h.mean()
    slope = float(np.cov(h, np.log(energy), ddof=0)[0, 1] / (h.var() + 0.1))
    shape = e.T @ e / len(e)
    shape = 0.5 * (shape / energy.mean() + np.eye(len(shape)))
    scale = float(np.mean(energy / np.exp(slope * (h - center))))
    return dict(
        gain=gain,
        center=float(center),
        slope=slope,
        shape=shape.tolist(),
        scale=scale,
        constant=float(energy.mean()),
    )


def inverse(op, xs, prior, params, vary):
    y, h, A, mid = reduce_rf(op, xs, TAU)
    # Condition on orthogonal RF energy. The delay weights omit the
    # density of this ancillary statistic, a working approximation.
    m, _, _ = conditional(mid, op.b[:, :D], op.c[:D, :D] / 2, np.eye(len(A)))
    B = params["gain"] * A
    scale = (
        params["scale"] * np.exp(params["slope"] * (h - params["center"]))
        if vary
        else np.full_like(h, params["constant"])
    )
    S = np.asarray(params["shape"])
    C = B.T @ prior @ B + scale[..., None, None] * S
    R = np.linalg.inv(C)
    gain = R @ B.T @ prior
    mu = np.einsum("ntd,ntdk->ntk", y, gain)
    cov = prior - prior @ B @ gain
    ll = -0.5 * (np.linalg.slogdet(C)[1] + np.einsum("ntd,ntde,nte->nt", y, R, y))
    return softmax(m + ll, axis=1), mu, 0.5 * (cov + cov.swapaxes(-1, -2))


def sample_change(law, seed, number=4096):
    w, mu, cov = law
    rng = np.random.default_rng(seed)
    j = np.stack([rng.choice(len(v), number, p=v) for v in w])
    i = np.arange(len(w))[:, None]
    chol = np.linalg.cholesky(cov)
    return mu[i, j] + np.einsum(
        "nsij,nsj->nsi", chol[i, j], rng.normal(size=(len(w), number, mu.shape[-1]))
    )


def predictions(f, delta, draws, truth):
    t = delta / 60
    proj = (t @ f.basis.T) / (t * t).sum(1, keepdims=True)
    a = np.einsum("bsk,bk->bs", draws, proj)
    lo, hi = np.quantile(a, [0.05, 0.95], axis=1)
    n = a.shape[1]
    crps = (
        np.abs(a - truth[:, None]).mean(1)
        - (np.sort(a) * (2 * np.arange(n) + 1 - n)).sum(1) / n**2
    )
    return np.stack([lo, a.mean(1), hi, crps], axis=1)


def pad(a, y):
    err = (
        np.maximum.reduce([a[:, 0] - y, y - a[:, 2], np.zeros(len(y))])
        .reshape(-1, 2)
        .max(1)
    )
    return float(np.sort(err)[int(np.ceil(0.9 * (len(err) + 1))) - 1])


def run(root):
    generate(root, True)
    simulate_all(root)
    paired_cache(root)
    calibration_cache(root)
    cache(root)
    evaluate(root)


def evaluate(root):
    f, operator = learn(root)
    bank = np.stack([coords(k) for k in TRAIN])
    model = lambda n: operator(weights(coords(n), bank))
    rho, prior = correlation(root, f, model)
    params = fit(root, f, model)
    print({k: v for k, v in params.items() if k != "shape"})
    codes = f.encode(fields()[:64].reshape(64, -1))
    result = dict(fit=params, cases={}, padding={})
    for j, key in enumerate(["Calibration", "Variable", "Matched", "Fresh", "Half"]):
        name = "Linear" if j == 0 else "Unseen"
        if j < 2:
            (xs, _, delta), truth = extra(root, "cal" if j == 0 else "test", name)
        else:
            xs, _, delta = (
                paired(root, name, True) if j == 2 else stress(root, key == "Half")
            )
            truth = np.full(len(delta), 30 if key == "Half" else 60)
        op = model(name)
        seed = [780, 781, 758, 759, 760][j]
        _, z, _ = Posterior(op, codes, 0.5).infer(
            np.concatenate(xs), draws=4096, seed=seed
        )
        neg, pos = np.split(z, 2)
        out = {}
        for tag in ["Product", "Common", "Shared", "Constant", "Conditional"]:
            if tag in ["Common", "Shared"]:
                neg, pos = draw(
                    joint(op, xs, prior, 0 if tag == "Common" else rho), seed
                )
            if tag in ["Constant", "Conditional"]:
                z = sample_change(
                    inverse(op, xs, prior, params, tag == "Conditional"), seed
                )
            else:
                z = pos - neg
            a = predictions(f, delta, z, truth)
            if j == 0:
                result["padding"][tag] = pad(a, truth)
            margin = result["padding"][tag]
            out[tag] = summarize(a, truth, margin)
            out[tag]["expanded_width"] = out[tag]["width"] + 2 * margin
            print(
                key,
                tag,
                *(
                    round(out[tag][k], 3)
                    for k in [
                        "rmse",
                        "crps",
                        "width",
                        "covered",
                        "both",
                        "expanded",
                        "expanded_width",
                    ]
                ),
            )
        result["cases"][key] = dict(truth=truth.tolist(), methods=out)
    print(result["padding"])
    (OUT / "conditional_error.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    names = ["Variable", "Matched", "Fresh", "Half"]
    for j, (tag, c) in enumerate(
        zip(
            ["Product", "Shared", "Constant", "Conditional"],
            ["#687b9a", "#b47648", "#97507b", "#007867"],
        )
    ):
        for b, k, title in zip(
            ax,
            ["crps", "covered", "width"],
            ["Local CRPS (m/s)", "90% coverage (%)", "Interval width (m/s)"],
        ):
            vals = [result["cases"][n]["methods"][tag][k] for n in names]
            if k == "covered":
                vals = [
                    100 * v / len(result["cases"][n]["truth"])
                    for v, n in zip(vals, names)
                ]
            b.bar(np.arange(4) + 0.20 * (j - 1.5), vals, 0.19, color=c, label=tag)
            b.set(xticks=range(4), xticklabels=names, title=title)
            b.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(90, color="#333333", ls="--", lw=1)
    ax[1].set_ylim(0, 105)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "conditional_error.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
