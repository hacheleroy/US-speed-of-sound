"""Enumerated joint pulse-echo posterior. Distances mm, times us, frequencies MHz."""

from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax, logsumexp
import matplotlib.pyplot as plt

OUT = Path("results/joint_echo")
LEVELS = np.array([1510.0, 1540.0, 1570.0])
MAPS = np.array(list(product(LEVELS, repeat=6)))
POINTS = np.array(list(product(np.linspace(-9, 9, 7), [17.0, 25.0])))
SIGMA = 0.42
HELD = np.array([[-10, -6], [-8, 2], [-2, 7], [4, 9], [7, -6], [10, 3]], float)


def layout(kind):
    x = np.linspace(-11, 11, 8)
    if kind == "central":
        x = x / 4
    return np.column_stack([x, x]), np.array(
        [5.0, 5.0, 5.0] if kind == "repeat" else [4.0, 5.0, 6.0]
    )


def lengths(pairs, points):
    """Split each ray at the three interior interfaces; preserve total length."""
    out = np.zeros((len(pairs), len(points), 6))
    for j, (x, z) in enumerate(points):
        for i, pair in enumerate(pairs):
            for a in pair:
                cuts = [0.0, 1.0, 13 / z]
                if a != x:
                    cuts.extend((u - a) / (x - a) for u in (-4, 4))
                cuts = np.unique(np.clip(cuts, 0, 1))
                mid = (cuts[1:] + cuts[:-1]) / 2
                ix = np.searchsorted([-4, 4], a + (x - a) * mid)
                np.add.at(
                    out[i, j],
                    ix + 3 * (z * mid >= 13),
                    np.hypot(x - a, z) * np.diff(cuts),
                )
    return out


def operator(maps, pairs, frequencies, points=POINTS):
    tau = np.einsum("arc,hc->har", lengths(pairs, points), 1000 / maps)
    p = np.exp(
        -2j * np.pi * tau[:, :, None, :] * np.array(frequencies)[None, None, :, None]
    )
    return p.reshape(len(maps), -1, len(points)) / np.sqrt(len(points))


def cn(g, shape):
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)) / np.sqrt(2)


def posterior(a, y, b, sigma=SIGMA):
    """rho|c,y is complex Gaussian; sum its means and predictions over c."""
    ah = a.conj().transpose(0, 2, 1)
    k = np.eye(a.shape[2]) + ah @ a / sigma**2
    z = ah @ y.T / sigma**2
    mean = np.linalg.solve(k, z)
    logp = (z.conj() * mean).sum(1).real - np.linalg.slogdet(k)[1][:, None]
    p = softmax(logp.T, 1)
    rho = np.einsum("nh,hrn->nr", p, mean)
    pred = np.einsum("nh,hfr,hrn->nf", p, b, mean, optimize=True)
    return p, rho, pred


def centered(x):
    return x - x.mean(1, keepdims=True)


def rms(x):
    return float(np.sqrt(np.mean(abs(x) ** 2)))


def interval(p, maps):
    mass = np.stack([p @ (maps == v) for v in LEVELS], -1)
    return LEVELS[(mass.cumsum(-1)[..., None] < np.array([0.05, 0.95])).sum(-2)]


def score(truth, rho, held, p, r, pred):
    est = p @ MAPS
    lo, hi = interval(p, MAPS).transpose(2, 0, 1)
    delta = est - truth
    per = np.mean(delta.reshape(-1, 4, 6) ** 2, (1, 2))
    return dict(
        rmse=rms(delta),
        contrast_rmse=rms(centered(delta)),
        reflectivity_nrmse=rms(r - rho) / rms(rho),
        unseen_nrmse=rms(pred - held) / rms(held),
        coverage=float(np.mean((lo <= truth) & (truth <= hi))),
        width=float((hi - lo).mean()),
        same_map_sd=rms(est.reshape(-1, 4, 6).std(1)),
        per_map_mse=per.tolist(),
    )


def simulate(truth, rho, pairs, freq, points):
    return np.einsum("nfr,nr->nf", operator(truth, pairs, freq, points), rho)


def robust(a, b, y, pairs, freq, sd, evidence=False):
    """Gaussian moment match after perturbing inverse speed independently per cell."""

    def paths(geom, f):
        return (
            lengths(geom, POINTS)[:, None, :, :] * np.asarray(f)[None, :, None, None]
        ).reshape(-1, len(POINTS), 6)

    d = paths(pairs, freq)
    u = paths(HELD, [4.5, 5.5])
    var = (2 * np.pi * 1000 * sd / 1540**2) ** 2

    def damp(x):
        return np.exp(-0.5 * var * np.sum(x**2, -1))

    # E[A A*], E[B A*] and E[A*]. Amplitudes are independent with unit variance.
    def cross(mat, dist):
        return np.einsum(
            "hir,hjr,ijr->hij",
            mat,
            a.conj(),
            damp(dist[:, None] - d[None]),
            optimize=True,
        )

    cov = cross(a, d) + SIGMA**2 * np.eye(len(d))
    z = np.linalg.solve(cov, y.T)
    lp = -(y.T.conj() * z).sum(1).real - np.linalg.slogdet(cov)[1][:, None]
    p = softmax(lp.T, 1)
    w = z * p.T[:, None, :]
    r = np.einsum("hdr,hdn->nr", a.conj() * damp(d), w)
    pred = np.einsum("hfd,hdn->nf", cross(b, u), w)
    if evidence:
        return (p, r, pred), logsumexp(lp, axis=0)
    return p, r, pred


def combine(a, b, y, pairs, freq):
    exact, l0 = robust(a, b, y, pairs, freq, 0, True)
    hazy, l1 = robust(a, b, y, pairs, freq, 10 / np.sqrt(3), True)
    w = softmax(np.stack([l0, l1]), axis=0)[1, :, None]
    return (
        exact,
        hazy,
        tuple((1 - w) * x + w * z for x, z in zip(exact, hazy)),
        float(w.mean()),
    )


def study():
    g = np.random.default_rng(814190)
    ids = np.repeat(g.choice(len(MAPS), 64, replace=False), 4)
    truth = MAPS[ids]
    rho = cn(g, (len(truth), len(POINTS)))
    noise = cn(g, (len(truth), 24)) * SIGMA
    displaced = POINTS.copy()
    displaced[:, 1] += g.choice([-1.0, 1.0], len(POINTS)) * 0.06
    b = operator(MAPS, HELD, [4.5, 5.5])
    result = dict(
        seed=814190,
        map_ids=ids[::4].tolist(),
        contrast_flat=rms(centered(truth)),
        flat=rms(truth - 1540),
        conditions={},
    )
    flat = np.where((MAPS == 1540).all(1))[0]
    for name in ["central", "repeat", "spread"]:
        pairs, freq = layout(name)
        a = operator(MAPS, pairs, freq)
        for setting, points in [("aligned", POINTS), ("shifted", displaced)]:
            y = simulate(truth, rho, pairs, freq, points) + noise
            held = simulate(truth, rho, HELD, [4.5, 5.5], points)
            p, r, pred = posterior(a, y, b)
            row = score(truth, rho, held, p, r, pred)
            _, r0, h0 = posterior(a[flat], y, b[flat])
            row.update(
                flat_unseen=rms(h0 - held) / rms(held),
                flat_reflectivity=rms(r0 - rho) / rms(rho),
            )
            result["conditions"][name + "_" + setting] = row
            print(
                name,
                setting,
                [round(x, 4) for x in row.values() if isinstance(x, float)],
            )
    idx = g.integers(64, size=(4000, 64))
    for a, b in [
        ("spread_aligned", "central_aligned"),
        ("spread_aligned", "repeat_aligned"),
        ("spread_shifted", "spread_aligned"),
    ]:
        diff = lambda row: np.sqrt(
            np.mean(np.array(result["conditions"][row]["per_map_mse"])[idx], axis=1)
        )
        result[a + "_minus_" + b] = np.quantile(
            diff(a) - diff(b), [0.025, 0.975]
        ).tolist()
    # Independent sensitivity across map and reflector geometries.
    gen = np.random.default_rng(814191)
    pairs, freq = layout("spread")
    a = operator(MAPS, pairs, freq)
    b = operator(MAPS, HELD, [4.5, 5.5])
    result["stress"] = {}
    offgrid = truth + np.repeat(gen.uniform(-10, 10, (64, 6)), 4, axis=0)

    # Same echoes, no changes to the previously scored discrete inverse.
    result["phase_control"] = {}
    for name, c in [("grid", truth), ("off_grid", offgrid)]:
        for error, geo in [(0, POINTS), (60, displaced)]:
            y = simulate(c, rho, pairs, freq, geo) + noise
            held = simulate(c, rho, HELD, [4.5, 5.5], geo)
            exact, hazy, mix, weight = combine(a, b, y, pairs, freq)
            baseline = score(c, rho, held, *exact)
            jitter = score(c, rho, held, *hazy)
            result["phase_control"][f"{name}_{error}"] = {
                "original": baseline,
                "moment": jitter,
                "mixture": score(c, rho, held, *mix),
                "mean_hazy_weight": weight,
                "flat": rms(centered(c)),
            }
            print(
                name,
                error,
                baseline["contrast_rmse"],
                jitter["contrast_rmse"],
                baseline["unseen_nrmse"],
                jitter["unseen_nrmse"],
            )

    def observe(c, geometry):
        return simulate(c, rho, pairs, freq, geometry), simulate(
            c, rho, HELD, [4.5, 5.5], geometry
        )

    for name, c in [("grid", truth), ("off_grid", offgrid)]:
        for error in (0, 60):
            batches = []
            for _ in range(8 if error else 1):
                geometry = POINTS.copy()
                geometry[:, 1] += gen.choice([-1.0, 1.0], len(POINTS)) * (error / 1000)
                data, hold = observe(c, geometry)
                prob, amp, pred = posterior(a, data + noise, b)
                batches.append(score(c, rho, hold, prob, amp, pred))
            result["stress"][f"{name}_{error}"] = {
                k: [r[k] for r in batches]
                for k in (
                    "rmse",
                    "contrast_rmse",
                    "reflectivity_nrmse",
                    "unseen_nrmse",
                    "width",
                    "coverage",
                )
            }
    return result


def plot(result):
    rows = result["conditions"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for j, (setting, c) in enumerate([("aligned", "#126f7a"), ("shifted", "#c55036")]):
        r = [rows[q + "_" + setting] for q in ["central", "repeat", "spread"]]
        for a, k in zip(ax, ["contrast_rmse", "reflectivity_nrmse", "unseen_nrmse"]):
            a.bar(
                np.arange(3) + (j - 0.5) * 0.36,
                [v[k] for v in r],
                0.34,
                color=c,
                label=["Known positions", "Depth error 60 µm"][j],
            )
            if k != "contrast_rmse":
                a.scatter(
                    np.arange(3) + (j - 0.5) * 0.36,
                    [v["flat_" + k.split("_")[0]] for v in r],
                    color="#273748",
                    marker="_",
                    s=110,
                    zorder=3,
                )
    ax[0].axhline(result["contrast_flat"], ls=":", color="#273748")
    ax[0].set_ylim(top=33)
    ax[0].legend(fontsize=8, loc="upper right")
    for a, title, unit in zip(
        ax,
        ["A   Local sound speed", "B   Complex reflectivity", "C   Held-out IQ"],
        ["Centred RMSE (m/s)", "Relative error", "Relative error"],
    ):
        a.set(title=title, ylabel=unit)
        a.set_xticks(
            np.arange(3), ["Narrow\n3 tones", "Wide\n1 repeated", "Wide\n3 tones"]
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "joint.png", dpi=155)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained")
    control = list(result["phase_control"].values())
    for i, (k, title, label) in enumerate(
        [
            ("contrast_rmse", "A   Speed contrast", "Centred RMSE (m/s)"),
            ("unseen_nrmse", "B   Held-out IQ", "Relative error"),
        ]
    ):
        for j, (m, c) in enumerate(
            [("original", "#126f7a"), ("moment", "#c55036"), ("mixture", "#665899")]
        ):
            ax[i].bar(
                np.arange(4) + 0.26 * (j - 1),
                [r[m][k] for r in control],
                0.25,
                color=c,
                label=["Discrete", "Phase uncertainty", "Model average"][j],
            )
        ax[i].set_xticks(
            range(4),
            ["Grid", "Grid + shift", "Off grid", "Off grid + shift"],
            fontsize=8,
        )
        ax[i].set(title=title, ylabel=label)
        ax[i].spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(top=36)
    ax[0].legend(fontsize=8, loc="upper left")
    fig.savefig(OUT / "phase.png", dpi=155)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    r = study()
    (OUT / "metrics.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    plot(r)
