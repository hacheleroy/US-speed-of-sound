"""Conditional speed maps under an empirical mixture prior and RF likelihood."""

from pathlib import Path
import tempfile, sys, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import logsumexp, softmax
import matplotlib.pyplot as plt
from joint_array import (
    OUT,
    STEP,
    ROI,
    maps,
    fields,
    local,
    pulse,
    compile_solver,
    paired_cache,
    paired,
    LAYOUTS,
    TRAIN,
    coords,
    weights,
    generate,
    simulate_all,
    data,
    learn,
    pack,
    D,
    TAU,
    rotate,
    noisy,
    aperture,
    PHANTOMS,
)


def calibration_cache(root):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        solver = compile_solver(folder)

        def one(i):
            path = root / f"cal75_{i}.npy"
            if not path.exists():
                np.save(
                    path,
                    np.stack(
                        [
                            pulse(solver, 8 + i % 6, "Linear", sign, background=i)
                            for sign in (-1, 1)
                        ]
                    ),
                )

        with ThreadPoolExecutor(3) as pool:
            for j, _ in enumerate(pool.map(one, range(64, 96))):
                if j % 4 == 0:
                    print("calibration", 64 + j, flush=True)


from speed_likelihood import Gaussian


def calibration(root):
    raw = np.stack([np.load(root / f"cal75_{i}.npy") for i in range(64, 96)])
    base = np.load(root / "map62_1_-1.npy")[0]
    x, z, _ = maps(STEP, 75200)
    delta = 2 * np.repeat(
        np.stack([local(x, z, 8 + i % 6)[ROI].ravel() for i in range(64, 96)]), 2, 0
    )
    rng = np.random.default_rng(75)
    d = rng.uniform(-0.45, 0.45, len(delta))
    snr = rng.uniform(5, 30, len(delta))
    return (
        [
            noisy((raw[:, j, 1:] - base).reshape(-1, 4, 8, 12), d, snr, 751, True)
            for j in range(2)
        ],
        d,
        delta,
    )


class Posterior:
    """A mixture in standardized map coordinates, conditioned analytically."""

    def __init__(self, op, z, h):
        if not 0 < h <= 1:
            raise ValueError("invalid bandwidth")
        self.centers = np.sqrt(1 - h * h) * (z if h < 1 else z[:1])
        self.h = h
        self.op = op

    def terms(self, u, L):
        b = self.op.b[:, :L]
        g = Gaussian(self.op.c[:L, :L] + self.h**2 * b.T @ b)
        a = g.precision @ b.T
        M = b @ a
        proj = u[:, :, :L] @ a
        v = self.centers
        ll = g.logp(u[:, :, :L])[:, :, None] + proj @ v.T - 0.5 * ((v @ M) * v).sum(1)
        return ll.reshape(len(u), -1), proj, M

    def infer(self, x, *, draws=0, seed=75, predict=False):
        u = np.stack([pack(rotate(x, d)) for d in TAU], 1) - self.op.m
        ll, proj, M = self.terms(u, D)
        w = softmax(ll, axis=1)
        h2 = self.h**2
        shrink = np.eye(len(M)) - h2 * M
        loc = (h2 * proj[:, :, None, :] + self.centers @ shrink).reshape(
            len(x), -1, len(M)
        )
        mean = np.einsum("nk,nkd->nd", w, loc)
        samples = nll = None
        if draws:
            rng = np.random.default_rng(seed)
            idx = np.stack([rng.choice(len(p), draws, p=p) for p in w])
            chol = np.linalg.cholesky(0.5 * h2 * (shrink + shrink.T))
            samples = (
                loc[np.arange(len(x))[:, None], idx]
                + rng.normal(size=(len(x), draws, len(M))) @ chol.T
            )
        if predict:
            joint = self.terms(u, u.shape[-1])[0]
            nll = (logsumexp(ll, axis=1) - logsumexp(joint, axis=1)) / (
                (u.shape[-1] - D) // 2
            )
        return mean, samples, nll


def intervals(model, f, pairs, seed):
    # The template enters the evaluation only. Draw from the product of
    # the two marginal posteriors, ignoring correlation across acquisitions.
    xs, _, delta = pairs
    mu, z, _ = model.infer(np.concatenate(xs), draws=4096, seed=seed)
    t = delta / 60
    proj = (t @ f.basis.T) / (t * t).sum(1, keepdims=True)
    a = np.einsum("bsk,bk->bs", np.diff(np.stack(np.split(z, 2)), axis=0)[0], proj)
    lo, hi = np.quantile(a, [0.05, 0.95], axis=1)
    mean = (np.diff(np.stack(np.split(mu, 2)), axis=0)[0] * proj).sum(1)
    n = a.shape[1]
    crps = (
        np.abs(a - 60).mean(1) - (np.sort(a) * (2 * np.arange(n) + 1 - n)).sum(1) / n**2
    )
    return np.stack([lo, mean, hi, crps], axis=1)


def errors(a):
    return (
        np.maximum.reduce([a[:, 0] - 60, 60 - a[:, 2], np.zeros(len(a))])
        .reshape(-1, 2)
        .max(1)
    )


def expansion(a):
    scores = errors(a)
    k = int(np.ceil(0.9 * (len(scores) + 1)))
    return float(np.sort(scores)[k - 1])


def run(root):
    generate(root, True)
    simulate_all(root)
    paired_cache(root)
    calibration_cache(root)
    f, operator = learn(root)
    bank = np.stack([coords(k) for k in TRAIN])
    z = f.encode(fields()[:64].reshape(64, -1))
    truth = np.repeat(fields()[160:].reshape(64, -1), 2, 0)
    cal = calibration(root)
    result = {}
    for h in [1.0, 0.8, 0.5]:
        rows = {}
        for j, name in enumerate(LAYOUTS):
            op = operator(weights(coords(name), bank))
            model = Posterior(op, z, h)
            if name == "Linear":
                ca = intervals(model, f, cal, 753)
                pad = expansion(ca)
                native = {
                    k: model.infer(aperture(k, 1), predict=True)[2].tolist()
                    for k in PHANTOMS
                }
                print("h, expansion, native", h, pad, np.mean(list(native.values())))
            x = data(root, name, True)[0]
            mu, _, nll = model.infer(x, predict=True)
            rmse = np.sqrt(((f.decode(mu) - truth) ** 2).mean(1))
            a = intervals(model, f, paired(root, name, True), 754 + j)
            miss = errors(a)
            rows[name] = dict(
                rmse=rmse.tolist(),
                masked=nll.tolist(),
                intervals=a.tolist(),
                covered=int((miss == 0).sum()),
                expanded=int((miss <= pad).sum()),
            )
            print(
                name,
                rmse.mean(),
                nll.mean(),
                a.mean(0),
                rows[name]["covered"],
                rows[name]["expanded"],
            )
        result[str(h)] = dict(
            expansion=pad, calibration=ca.tolist(), native=native, sim=rows
        )
    (OUT / "map_posterior.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (k, color) in enumerate(zip(result, ["#3e5178", "#008574", "#be6930"])):
        r = result[k]
        x = np.arange(5) + 0.22 * (j - 1)
        vals = list(r["sim"].values())
        ax[0].plot(
            x, [np.mean(v["rmse"]) for v in vals], "o", color=color, label=f"h = {k}"
        )
        ax[1].bar(x, [v["expanded"] for v in vals], 0.20, color=color, alpha=0.32)
        ax[1].bar(x, [v["covered"] for v in vals], 0.20, color=color)
        a = np.array(vals[-1]["intervals"])
        xx = np.arange(len(a)) + 0.23 * (j - 1)
        ax[2].vlines(xx, a[:, 0], a[:, 2], color=color, lw=1.6)
        ax[2].scatter(xx, a[:, 1], color=color, s=12)
    ax[0].set(title="Map RMSE (m/s)")
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].set(title="Both contrasts covered (of 6)", ylim=(0, 6.6), yticks=[0, 2, 4, 6])
    ax[1].set_xlabel("Pale extension after calibration")
    for b in ax[:2]:
        b.set(xticks=range(5), xticklabels=list(LAYOUTS))
    ax[2].axhline(60, color="#333333", ls="--", lw=1)
    ax[2].set(
        title="Unseen array · local change (m/s)",
        xticks=np.arange(6) * 2 + 0.5,
        xticklabels=range(1, 7),
        xlabel="Background · two contrasts each",
    )
    for b in ax:
        b.spines[["top", "right"]].set_visible(False)
        b.tick_params(axis="x", labelsize=9)
    fig.savefig(OUT / "map_posterior.png", dpi=160)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
