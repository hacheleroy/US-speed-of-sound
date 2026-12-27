"""Spatial reflectivity covariance and delay-screen uncertainty in native RF."""

import sys, json
import numpy as np
from scipy.special import softmax, logsumexp
from speckle_model import adj, operator, NOISE, GRID
from continuous_echo import OUT
import matplotlib.pyplot as plt

LENGTH = 0.15e-3
JITTER = 45e-9
RX_LENGTH = 1.5e-3
LABELS = ["Independent", "Correlated", "Delay", "Both", "Wide", "Mixed"]


def kernel(x, length):
    d = x[:, None] - x[None]
    return np.exp(-0.5 * np.sum(d * d, axis=-1) / length**2)


def decay(rx, freq, nt, sigma=JITTER):
    # Expected phase difference for a common Gaussian delay field across Rx.
    r = kernel(rx, RX_LENGTH)
    return np.exp(
        -((2 * np.pi * freq[:, None, None] * sigma) ** 2)
        * (1 - r.repeat(nt, 0).repeat(nt, 1))
    )


def support(depth, width):
    return kernel(np.linspace(-1, 1, 41)[:, None] * depth * width, LENGTH)


def infer(K, y, n=32):
    # y: frequency, channel, replicate. Only inputs inform speed and scale.
    a = K[:, :, :n, :n] + NOISE * np.eye(n)
    coef = np.linalg.solve(a, y[None, :, :n])
    power = (y[None, :, :n].conj() * coef).sum(-2).real.clip(min=1e-30)
    logp = (-np.linalg.slogdet(a)[1][..., None] - n * np.log(power / n)).sum(1)
    return logp, K[:, :, n:, :n] @ coef


def posterior(fits, y, n=32):
    # Give equal prior mass to each nuisance setting and grid point.
    lp = np.stack([f[0] for f in fits])
    p = softmax(lp, axis=(0, 1))
    mean = GRID @ p.sum(0)
    pred = sum(np.einsum("sj,sfhj->fhj", weight, f[1]) for weight, f in zip(p, fits))
    nmse = (abs(pred - y[:, n:]) ** 2).sum((0, 1)) / (abs(y[:, n:]) ** 2).sum((0, 1))
    return logsumexp(lp, axis=0) - np.log(len(fits)), mean, nmse, p.sum(1)


def synthetic(make, rx, nt, depth, freq, seed, m=32):
    # Simulate the nonlinear screen, shared across frequencies. Inference uses only its second moment.
    r = np.random.default_rng(seed)
    speeds = r.uniform(1400, 1640, m)
    A = make(0.06, speeds)

    def cn(shape):
        return (r.normal(size=shape) + 1j * r.normal(size=shape)) / np.sqrt(2)

    L = np.linalg.cholesky(support(depth, 0.06) + 1e-12 * np.eye(41))
    rho = L @ cn((len(freq), 41, m))
    field = np.einsum("jfnr,frj->fnj", A, rho)
    tau = (
        JITTER
        * np.linalg.cholesky(kernel(rx, RX_LENGTH) + 1e-12 * np.eye(len(rx)))
        @ r.normal(size=(len(rx), m))
    )
    phase = np.exp(-2j * np.pi * freq[:, None, None] * tau.repeat(nt, axis=0)[None])
    return speeds, field * phase + np.sqrt(NOISE) * cn(field.shape)


def evaluate(tx, rx, center, normal, depth, freq, angles, y, seed):
    def make(width, speeds):
        return operator(tx, rx, center, normal, depth, freq, width, speeds, angles)

    obs = y[..., None]
    if seed is not None:
        speeds, z = synthetic(make, rx, len(tx), depth, freq, seed)
        obs = np.concatenate([obs, z], -1)
    fits = []
    D = decay(rx, freq, len(tx))
    for width in [0.06, 0.24]:
        A = make(width, GRID)
        for cov in [A @ adj(A), A @ support(depth, width) @ adj(A)]:
            fits.extend([infer(cov, obs), infer(cov * D, obs)])
    combos = [[0], [2], [1], [3], [7], list(range(8))]
    entries = []
    sims = []
    for group in combos:
        lp, mu, err, weight = posterior([fits[j] for j in group], obs)
        entries.append(
            dict(
                loglik=lp[:, 0] - lp[:, 0].max(),
                mean=mu[0],
                nmse=err[0],
                mass=np.bincount(group, weights=weight[:, 0], minlength=8),
            )
        )
        if seed is not None:
            sims.append(np.stack([mu[1:] - speeds, err[1:]]))
    return entries, np.stack(sims) if sims else None


def main():
    from speckle_rf import DIR, UNC, EXTERNAL

    report = dict(
        methods=LABELS,
        settings=dict(length_m=LENGTH, delay_sd_s=JITTER, screen_length_m=RX_LENGTH),
        files={},
    )
    files = report["files"]
    refs = []
    local = []
    pooled = []
    for key in UNC + list(EXTERNAL):
        a = np.load(DIR / (key + "correlated.npz"))
        files[key] = dict(
            nmse=a["nmse"].mean(0).tolist(),
            per_tile=a["nmse"].tolist(),
            local=a["mean"].tolist(),
            mix_mass=a["mass"][:, -1].mean(0).tolist(),
        )
        if key in UNC:
            refs.append(a["ref"].flatten())
            local.append(a["mean"])
            pooled.append(softmax(a["loglik"].sum(0), axis=-1) @ GRID)
            files[key]["reference"] = refs[-1].tolist()
            files[key]["pooled"] = pooled[-1].tolist()
        if key == UNC[0]:
            s = a["sims"]
            report["synthetic"] = dict(
                rmse=np.sqrt((s[:, :, 0] ** 2).mean((0, 2))).tolist(),
                nmse=s[:, :, 1].mean((0, 2)).tolist(),
            )
    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    report["nmse"] = {
        name: np.mean([files[k]["nmse"] for k in keys], 0).tolist()
        for name, keys in groups.items()
    }
    y = np.array(refs)[..., None]

    def rms(d):
        return np.sqrt((d * d).mean((0, 1))).tolist()

    d = np.array(local) - y
    report["UNC"] = dict(
        absolute=rms(d),
        centered=rms(d - d.mean(1, keepdims=True)),
        pooled=rms(np.array(pooled)[:, None, :] - y),
        constant=rms(y - y.mean(1, keepdims=True))[0],
    )
    print({k: v for k, v in report.items() if k != "files"})
    (OUT / "correlated.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 4.35), layout="constrained")
    names = ["Base", "Corr.", "Delay", "Both", "Wide", "Mix"]
    x = np.arange(6)
    for a, title, values in zip(
        ax[:2],
        ["A   Simulated speed RMSE (m/s)", "B   Centered UNC RMSE (m/s)"],
        [report["synthetic"]["rmse"], report["UNC"]["centered"]],
    ):
        bars = a.bar(
            x,
            values,
            color=["#354c70", "#628ca1", "#b26935", "#008575", "#98537b", "#564490"],
        )
        a.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        a.set_ylim(0, 1.15 * max(values))
        a.set_title(title, fontsize=11)
    ax[1].axhline(report["UNC"]["constant"], ls="--", c=".25", label="Constant map")
    ax[1].legend(frameon=True, framealpha=1, fontsize=8, loc="lower right")
    for j, (k, v) in enumerate(report["nmse"].items()):
        ax[2].bar(
            x + 0.26 * (j - 1),
            v,
            0.245,
            label=k,
            color=["#354c70", "#008575", "#b26935"][j],
        )
    ax[2].set_title("C   Held-out spectral NMSE", fontsize=11)
    ax[2].axhline(1, ls="--", color=".2")
    ax[2].legend(loc="lower center", framealpha=1, frameon=True, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.set_xticks(x, names, rotation=35, ha="right", fontsize=9)
    fig.savefig(OUT / "correlated.png", dpi=150)


if __name__ == "__main__":
    from speckle_rf import run, UNC, EXTERNAL

    for k in sys.argv[1:] or UNC + list(EXTERNAL):
        run(k, evaluate, "correlated")
    if not sys.argv[1:]:
        main()
