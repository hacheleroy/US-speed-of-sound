"""Joint pulse-echo inference with independent reference values reserved for scoring."""

import json
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
import matplotlib.pyplot as plt
from wave_field import C, I, geometry, read, adj, cn, times, OUT

SPEED = np.arange(1380.0, 1661.0, 10.0)
PITCH = np.array([0.96, 0.98, 1.0, 1.02, 1.04])
POWER = np.array([0.01, 0.05, 0.20])
TAGS = ["Fixed", "Geometry", "Joint", "Flat"]


def design(t, speed=SPEED, pitch=PITCH):
    # Effective lateral aperture stretch about the centre of each tile.
    c = speed[:, None, None, None]
    n = t["normal"]
    tangent = np.array([n[1], -n[0]])
    lat, z = np.meshgrid(
        np.linspace(-0.06, 0.06, 17) * t["depth"], [-0.0004, 0.0, 0.0004]
    )
    q = (
        t["center"]
        + (t["depth"] * c / C + z.ravel()[None, None, :, None]) * n
        + lat.ravel()[:, None] * tangent
    )

    def path(points):
        off = (points - t["center"]) @ tangent
        sensors = points + (pitch[:, None, None] - 1) * off[:, None] * tangent
        return np.linalg.norm(sensors[:, :, None] - q[:, :, None], axis=-1) / c

    rx = path(t["rx"])
    if len(t["ang"]):
        sx = np.sin(t["ang"]) / C
        sz = np.sqrt(1 / c**2 - sx[:, None] ** 2)
        tx = sx[:, None] * q[:, :, None, :, 0] + sz * q[:, :, None, :, 1]
    else:
        tx = path(t["tx"])
    dt = rx[:, :, :, None] + tx[:, :, None] - times(t, np.zeros(1), np.zeros(1))
    omega = 2 * np.pi * t["freq"][:, None, None]
    return np.exp(
        -1j * omega * dt.reshape(len(speed), len(pitch), 1, 32, -1)
    ) / np.sqrt(lat.size)


def likelihood(A, y):
    # y[file,band,channel]. Marginalize 51 independent circular complex
    # reflectivities per band. Diagonalize once for all signal fractions.
    d, V = np.linalg.eigh(A @ adj(A))
    d = d.clip(0)
    z = np.einsum("...fji,bfj->b...fi", V.conj(), y)
    var = (1 - POWER) + d[..., None] * POWER
    return -(np.log(var) + (abs(z) ** 2)[..., None] / var).sum((-3, -2))


def posterior(L, tag):
    # Speed and aperture scale are shared, power varies independently by tile.
    speed_prior = -0.5 * ((SPEED - C) / 60) ** 2
    geo_prior = -0.5 * ((PITCH - 1) / 0.02) ** 2
    if tag == "Fixed":
        geo_prior[PITCH != 1] = -np.inf
    if tag == "Flat":
        speed_prior *= 0.0
    if tag in ("Fixed", "Geometry"):
        marginal = L[..., 1]
    else:
        marginal = logsumexp(L, axis=-1) - np.log(len(POWER))
    p = softmax(marginal.sum(0) + speed_prior[:, None] + geo_prior, axis=None)
    m = float(p.sum(1) @ SPEED)
    g = float(p.sum(0) @ PITCH)
    sd = np.sqrt(p.sum(1) @ (SPEED - m) ** 2)
    sg = np.sqrt(p.sum(0) @ (PITCH - g) ** 2)
    corr = float((SPEED - m) @ p @ (PITCH - g) / max(sd * sg, 1e-14))
    alpha = (
        np.einsum("tcga,cg,a->t", softmax(L, axis=-1), p, POWER)
        if tag in ("Joint", "Flat")
        else np.full(len(L), POWER[1])
    )
    cdf = np.cumsum(p.sum(1))
    return dict(
        mean=m,
        sd=float(sd),
        interval=SPEED[np.searchsorted(cdf, [0.1, 0.9])].tolist(),
        pitch=g,
        pitch_sd=float(sg),
        correlation=corr,
        signal=alpha.tolist(),
        prob=p.tolist(),
    )


def simulate(A, ic, ig, g, draws):
    a = A[ic, ig]
    return np.sqrt(0.05) * (a @ cn(g, (draws, 3, a.shape[-1], 1)))[..., 0] + np.sqrt(
        0.95
    ) * cn(g, (draws, 3, a.shape[1]))


def run():
    archive = json.loads((OUT / "wave_field.json").read_text())["files"]
    out = dict(
        speed=SPEED.tolist(),
        pitch=PITCH.tolist(),
        power=POWER.tolist(),
        files={},
        matched={},
    )
    for name in ("Waterloo", "UNC"):
        keys = list(archive[name])
        tiles = geometry(keys[0])
        Y = np.stack([read(k)[0].reshape(24, 3, 32) for k in keys])
        for k in keys:
            assert all(
                np.allclose(a[s], b[s]) for a, b in zip(tiles, geometry(k)) for s in a
            )
        group = out["files"][name] = {k: {} for k in keys}
        rng = np.random.default_rng(814)
        sims = [(6, 1), (20, 3)]
        L = []
        controls = []
        for i, t in enumerate(tiles):
            A = design(t)[..., I, :]
            L.append(likelihood(A, Y[:, i, :, I].transpose(1, 2, 0)))
            paired = np.concatenate([simulate(A, ic, ig, rng, 12) for ic, ig in sims])
            controls.append(likelihood(A, paired))
        for k, log in zip(keys, np.stack(L, axis=1)):
            item = group[k]
            for tag in TAGS:
                item[tag] = posterior(log, tag)
            # Tile-wise diagnostic for the simulated radial path maps.
            if name == "UNC":
                item["local"] = [posterior(v[None], "Joint")["mean"] for v in log]
            # Read reference values only after fitting. Never pass them to the likelihood.
            with np.load(Path("native") / (k + "field.npz")) as src:
                ref = src["ref"]
            item["target"] = float(ref.mean())
            if ref.ndim:
                item["radial"] = ref.tolist()
                item["local_mae"] = float(
                    np.mean(abs(np.array(item["local"]) - ref.ravel()))
                )
            item["ray"] = archive[name][k]["Ray"]["mean"]
            print(
                k,
                item["target"],
                item["Joint"]["mean"],
                item["Joint"]["pitch"],
                flush=True,
            )
        sim = out["matched"][name] = []
        for j, L0 in enumerate(np.stack(controls, axis=1)):
            ic, ig = sims[j // 12]
            a = posterior(L0, "Joint")
            sim.append(
                dict(
                    c=float(SPEED[ic]),
                    stretch=float(PITCH[ig]),
                    estimated=a["mean"],
                    pitch=a["pitch"],
                )
            )
    (OUT / "joint_reference.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    rows = list(out["files"]["Waterloo"].values())
    for i, r in enumerate(rows):
        a, b = r["Joint"]["interval"]
        ax[0].plot([i, i], [a, b], lw=3, color="#00786c", alpha=0.6)
    for k, c, marker in [
        ("target", "#aa5528", "D"),
        ("Joint", "#00786c", "o"),
        ("ray", "#395b98", "x"),
    ]:
        ax[0].scatter(
            range(3),
            [r[k]["mean"] if k == "Joint" else r[k] for r in rows],
            label=dict(target="Transmission", Joint="Joint", ray="Ray")[k],
            color=c,
            marker=marker,
        )
    ax[0].axhline(C, ls="--", color="grey", lw=0.8)
    ax[0].set(
        xticks=range(3),
        xticklabels=list(out["files"]["Waterloo"]),
        ylabel="Speed (m/s)",
    )
    ax[0].legend(frameon=False, fontsize=8, ncol=2)
    p = np.asarray(rows[1]["Joint"]["prob"])
    ax[1].imshow(
        p.T,
        aspect="auto",
        origin="lower",
        extent=[1375, 1665, 0.95, 1.05],
        cmap="Blues",
    )
    ax[1].axvline(rows[1]["target"], color="#aa5528", ls="--")
    ax[1].set(xlabel="Speed (m/s)", ylabel="Aperture scale")
    for j, (name, group) in enumerate(out["files"].items()):
        v = [
            np.mean(
                [
                    abs((C if k == "Prior" else r[k]["mean"]) - r["target"])
                    for r in group.values()
                ]
            )
            for k in ["Prior", "Fixed", "Geometry", "Joint", "Flat"]
        ]
        ax[2].bar(
            np.arange(5) + 0.37 * (j - 0.5),
            v,
            0.36,
            label=name,
            color=["#00786c", "#3e5a89"][j],
        )
    ax[2].set(
        xticks=np.arange(5),
        xticklabels=["1540", "Fixed", "Geo", "Joint", "Flat"],
        ylabel="Absolute error (m/s)",
    )
    ax[2].legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    for a, title in zip(
        ax, ["A   Calf recordings", "B   W13 posterior", "C   Mean file error"]
    ):
        a.set_title(title, fontsize=11, loc="left")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "joint_reference.png", dpi=165)


if __name__ == "__main__":
    run()
