"""Multivariate discrepancy conditioned on geometry and latent local changes."""

from pathlib import Path
import tempfile, sys, json
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import softmax
from conditional_error import (
    OUT,
    TRAIN,
    LAYOUTS,
    TAU,
    STEP,
    D,
    ROI,
    compile_solver,
    pulse,
    local,
    maps,
    learn,
    fields,
    coords,
    weights,
    rotate,
    pack,
    reduce_rf,
    conditional,
    extra,
    scenarios,
    cache,
    noisy,
    generate,
    simulate_all,
    paired_cache,
    pad,
    summarize,
)


def added():
    rng = np.random.default_rng(780)
    for k in range(88):
        if k < 64:
            # Two amplitudes per location and training geometry.
            yield "train", 224 + k, TRAIN[k % 4], (k // 4) % 8, float(
                rng.uniform(8, 51) if k < 32 else rng.uniform(51, 95)
            )
        else:
            yield "new", 224 + k, "Unseen", 8 + k % 6, float(rng.uniform(8, 95))


def simulate(root):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        solver = compile_solver(d)
        for split, i, name, j, amp in added():
            file = root / f"pair78_{i}.npy"
            if not file.exists():
                np.save(
                    file,
                    np.stack(
                        [
                            pulse(solver, j, name, s * amp / 60, background=i)
                            for s in [-1, 1]
                        ]
                    ),
                )
            if i % 8 == 0:
                print(split, i, flush=True)


from conditional_error import (
    fit as previous_fit,
    inverse as previous_inverse,
    sample_change,
    predictions,
)
from paired_posterior import correlation


def batch(root, split, name):
    entries = [r for r in added() if (r[0], r[2]) == (split, name)]
    base = np.load(
        root / ("map62_1_-1.npy" if name == "Linear" else f"rf72_{name}_-1.npy")
    )[0]
    raw = np.stack([np.load(root / f"pair78_{i}.npy") for _, i, _, _, _ in entries])
    x, z, _ = maps(STEP, 75200)
    delta = 2 * np.repeat(
        np.stack([local(x, z, j)[ROI].ravel() for _, _, _, j, _ in entries]), 2, 0
    )
    truth = np.repeat([a for _, _, _, _, a in entries], 2)
    seed = 7800 + entries[0][1]
    rng = np.random.default_rng(seed)
    d = rng.uniform(-0.45, 0.45, len(truth))
    snr = rng.uniform(5, 30, len(truth))
    xs = [
        noisy((raw[:, i, 1:] - base).reshape(-1, 4, 8, 12), d, snr, seed + 1, True)
        for i in [0, 1]
    ]
    return (xs, d, delta), truth


def depth(delta):
    _, z, _ = maps(STEP, 75200)
    return (delta @ z[ROI].ravel()) / delta.sum(1)


def descriptors(name, z, amp):
    pitch, radius = LAYOUTS[name]
    return np.column_stack(
        [
            np.full(len(z), (pitch - 1) / 0.25),
            np.full(len(z), 12 / radius if radius else 0),
            (np.asarray(z) - 2.5) / 0.35,
            (np.abs(amp) - 50) / 30,
        ]
    )


def calibration_data(op, f, pairs, truth, name):
    xs, d, delta = pairs
    y, h, A, _ = reduce_rf(op, xs, [d])
    x = f.encode(f.offset + delta * truth[:, None] / 60) @ A
    return x, y[:, 0], h[:, 0], descriptors(name, depth(delta), truth)


def fit(root, f, model):
    rows = [
        calibration_data(model(name), f, *loader(root, "train", name), name)
        for name in TRAIN
        for loader in (extra, batch)
    ]
    x, y, h, F = map(np.concatenate, zip(*rows))
    gain = float((x * y).sum() / (x * x).sum())
    e = y - gain * x
    energy = np.mean(e * e, 1)
    center = h.mean()
    slope = float(np.cov(h, np.log(energy), ddof=0)[0, 1] / (h.var() + 0.1))
    scale = np.mean(energy / np.exp(slope * (h - center)))
    E = e / np.sqrt(scale * np.exp(slope * (h - center)))[:, None]
    return dict(
        gain=gain, center=float(center), slope=slope, scale=float(scale), F=F, E=E
    )


def covariance(params, F, kind):
    # Positive kernel weights pool full residual outer products. The ridge
    # targets the local mean eigenvalue and ensures positive definiteness.
    u = params["F"]
    e = params["E"]
    if kind == "Pooled":
        cols = []
    elif kind == "Geometry":
        cols = [0, 1]
    elif kind == "Full":
        cols = [0, 1, 2, 3]
    else:
        raise ValueError(kind)
    w = softmax(-0.5 * ((F[:, None, cols] - u[None, :, cols]) ** 2).sum(2), axis=1)
    c = (w @ (e[:, :, None] * e[:, None, :]).reshape(len(e), -1)).reshape(
        len(w), 16, 16
    )
    return (
        0.5 * c + 0.5 * np.eye(16) * np.trace(c, axis1=-1, axis2=-2)[:, None, None] / 16
    )


def scale_h(params, h):
    return params["scale"] * np.exp(params["slope"] * (h - params["center"]))


def true_loss(params, case, kind):
    # Separate diagnostic using known physical parameters only for scoring.
    x, y, h, F = case
    e = y - params["gain"] * x
    c = covariance(params, F, kind) * scale_h(params, h)[:, None, None]
    return (
        0.5
        * (
            np.linalg.slogdet(c)[1]
            + np.einsum("bi,bij,bj->b", e, np.linalg.inv(c), e)
            + 16 * np.log(2 * np.pi)
        )
        / 16
    )


def candidates():
    x, z, _ = maps(STEP, 75200)
    grid = np.array(
        [
            np.exp(-0.5 * (((x - c) / 0.68) ** 2 + ((z - d) / 0.43) ** 2))[ROI].ravel()
            for d in [2.1, 2.5, 2.9]
            for c in np.linspace(-2.1, 2.1, 7)
        ]
    )
    a = np.arange(-100, 101, 5)
    return np.repeat(grid, len(a), 0), np.tile(a, len(grid))


def posterior(f, op, xs, name, params, kind):
    # No true depth, amplitude, template or delay enters inference.
    y, h, A, mid = reduce_rf(op, xs, TAU)
    m, _, _ = conditional(mid, op.b[:, :D], op.c[:D, :D] / 2, np.eye(len(A)))
    grid, a = candidates()
    B = params["gain"] * f.encode(f.offset + grid * a[:, None]) @ A
    F = descriptors(name, depth(grid), a)
    c = covariance(params, F, kind)
    precision = np.linalg.inv(c)
    logdet = np.linalg.slogdet(c)[1]
    # The scale depends on the observation and delay, not on the grid.
    s = scale_h(params, h)
    evidence = []
    for j in range(len(TAU)):
        err = y[:, j, None, :] - B
        q = np.einsum("bgi,gij,bgj->bg", err, precision, err, optimize=True)
        ll = m[:, j, None] - 0.5 * (
            q / s[:, j, None] + logdet + 16 * np.log(s[:, j, None])
        )
        evidence.append(ll)
    return softmax(np.logaddexp.reduce(evidence, axis=0), axis=1)


def intervals(p, delta, truth):
    # Exact discrete quantiles and CRPS for projected local changes.
    grid, a = candidates()
    t = delta / 60
    v = ((t @ grid.T) / (t * t).sum(1, keepdims=True)) * a
    idx = np.argsort(v, axis=1)
    v, p = [np.take_along_axis(x, idx, axis=1) for x in (v, p)]
    c = p.cumsum(1)

    def quantile(q):
        return v[np.arange(len(v)), (c >= q).argmax(1)]

    crps = (p * np.abs(v - truth[:, None])).sum(1) - (p * v * (2 * c - p - 1)).sum(1)
    return np.column_stack([quantile(0.05), (v * p).sum(1), quantile(0.95), crps])


def run(root):
    generate(root, True)
    simulate_all(root)
    paired_cache(root)
    cache(root)
    simulate(root)
    evaluate(root)


def evaluate(root):
    f, operator = learn(root)
    bank = np.stack([coords(k) for k in TRAIN])
    model = lambda n: operator(weights(coords(n), bank))
    params = fit(root, f, model)
    old = previous_fit(root, f, model)
    _, prior = correlation(root, f, model)
    out = dict(
        cases={},
        padding={},
        fit={k: v for k, v in params.items() if k not in ["F", "E"]},
    )
    for key, name, loader, seed in [
        ("cal", "Linear", extra, 780),
        ("test", "Unseen", extra, 781),
        ("new", "Unseen", batch, 782),
    ]:
        pairs, truth = loader(root, key, name)
        xs, d, delta = pairs
        op = model(name)
        diagnostic = calibration_data(op, f, pairs, truth, name)
        result = {}
        for tag in ["Previous", "Pooled", "Geometry", "Full"]:
            if tag == "Previous":
                law = previous_inverse(op, xs, prior, old, True)
                a = predictions(f, delta, sample_change(law, seed), truth)
            else:
                p = posterior(f, op, xs, name, params, tag)
                a = intervals(p, delta, truth)
            if key == "cal":
                out["padding"][tag] = pad(a, truth)
            v = summarize(a, truth, out["padding"][tag])
            if tag != "Previous":
                v["truth_nll"] = true_loss(params, diagnostic, tag).tolist()
            result[tag] = v
            print(
                key,
                tag,
                *(
                    round(v[k], 4)
                    for k in ["rmse", "crps", "width", "covered", "both", "expanded"]
                ),
                round(np.mean(v.get("truth_nll", [0])), 6),
                flush=True,
            )
        out["cases"][key] = dict(
            methods=result, truth=truth.tolist(), depth=depth(delta).tolist()
        )
    print(out["padding"])
    (OUT / "multivariate_rf.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(obj):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Previous", "Pooled", "Geometry", "Full"],
            ["#687b9a", "#b47648", "#97507b", "#007867"],
        )
    ):
        for b, k, title in zip(
            ax,
            ["rmse", "crps", "covered"],
            ["Local RMSE (m/s)", "Local CRPS (m/s)", "90% coverage (%)"],
        ):
            vals = [obj["cases"][n]["methods"][tag][k] for n in ["test", "new"]]
            if k == "covered":
                vals = 100 * np.array(vals) / [24, 48]
            b.bar(np.arange(2) + 0.18 * (j - 1.5), vals, 0.17, color=c, label=tag)
            b.set(
                xticks=range(2),
                xticklabels=["Earlier 12 media", "New 24 media"],
                title=title,
            )
            b.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(90, color="#333333", ls="--", lw=1)
    ax[2].set_ylim(0, 105)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "multivariate_rf.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
