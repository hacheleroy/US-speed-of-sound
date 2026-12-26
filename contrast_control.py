"""Numerical quadrature for one known contrast pattern and one unknown delay slope."""

import json
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from continuous_echo import OUT, design, cn, SIGMA

PATTERN = np.array([-1.0, 0.0, 1.0, 1.0, 0.0, -1.0])


def state(a, b):
    return np.column_stack([a[:, None] * PATTERN, np.zeros(len(a)), b])


def solve(y, n, unknown):
    a, b = np.meshgrid(
        np.linspace(-4, 4, n), np.linspace(-4, 4, n) if unknown else np.zeros(1)
    )
    u = state(a.ravel(), b.ravel())
    a, b = a.ravel(), b.ravel()
    ll = []
    for block in np.array_split(u, (len(u) + 511) // 512):
        A = design(block)
        ah = A.conj().transpose(0, 2, 1)
        K = ah @ A / SIGMA**2 + np.eye(A.shape[-1])
        z = ah @ y.T / SIGMA**2
        ll.append(
            (z.conj() * np.linalg.solve(K, z)).sum(1).real
            - np.linalg.slogdet(K)[1][:, None]
        )
    logp = np.concatenate(ll).T - 0.5 * (a * a + b * b)
    logp[:, abs(a) == 4] -= np.log(2)
    logp[:, abs(b) == 4] -= np.log(2)
    post = softmax(logp, axis=-1)
    return 22 * (post @ a), 20 * (post @ b)


def main():
    g = np.random.default_rng(251)
    a, b = g.normal(size=(2, 128))
    rho = cn(g, (len(a), 14))
    y = (design(state(a, b)) @ rho[..., None])[..., 0] + SIGMA * cn(g, (len(a), 24))
    report = {"cases": len(y)}
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.35), layout="constrained")
    losses = []
    for axis, mode in zip(ax, ["fixed", "slope"]):
        small, _ = solve(y, 161 if mode == "slope" else 641, mode == "slope")
        est, delay = solve(y, 321 if mode == "slope" else 1281, mode == "slope")
        losses.append((est - 22 * a) ** 2)
        report[mode] = dict(
            amplitude_rmse=float(np.sqrt(np.mean((est - 22 * a) ** 2))),
            refinement_rms=float(np.sqrt(np.mean((small - est) ** 2))),
            slope_rmse_ns=float(np.sqrt(np.mean((delay - 20 * b) ** 2))),
        )
        axis.scatter(
            22 * a, est - 22 * a, s=11, c="#c36136" if mode == "fixed" else "#147b7b"
        )
        axis.axhline(0, ls=":", color=".25")
        axis.set(
            xlabel="True amplitude (m/s)",
            ylabel="Estimation error (m/s)",
            title="Fixed timing" if mode == "fixed" else "Unknown delay slope",
            xlim=(-72, 72),
        )
        axis.spines[["top", "right"]].set_visible(False)
    lim = max(max(abs(t) for t in axis.get_ylim()) for axis in ax)
    for axis in ax:
        axis.set_ylim(-lim, lim)
    idx = g.integers(len(y), size=(4000, len(y)))
    delta = np.sqrt(losses[1][idx].mean(1)) - np.sqrt(losses[0][idx].mean(1))
    report["paired_delta_95"] = np.quantile(delta, [0.025, 0.975]).tolist()
    report["improved_count"] = int((losses[1] < losses[0]).sum())
    print(report)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "control.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig.savefig(OUT / "control.png", dpi=150)


if __name__ == "__main__":
    main()
