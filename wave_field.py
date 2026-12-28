"""Speed-dependent reflection distributions using the angular spectrum of the wave equation."""

import json
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
import matplotlib.pyplot as plt
from matrix_field import read, weights, adj, cn, OUT
from angular_speed import delays, C
from pulse_field import times

SPEED = np.arange(1460.0, 1621.0, 10.0)
BASE = len(SPEED) // 2
I, J = (
    np.arange(32).reshape(8, 4)[:, :2].flatten(),
    np.arange(32).reshape(8, 4)[:, 2:].flatten(),
)
TAGS = ["Fixed", "Ray", "Wave"]


def spectrum(points, t, speeds, mu):
    # Tangential slowness is fixed across speeds. Longitudinal wavenumber
    # solves the homogeneous Helmholtz equation with propagating modes only.
    n = t["normal"]
    x, z = (points - t["center"]) @ np.array([n[1], -n[0]]), (points - t["center"]) @ n
    omega = 2 * np.pi * t["freq"][:, None, None]
    kx = omega * mu / C
    kz = np.sqrt((omega / speeds[:, None, None, None]) ** 2 - kx**2)
    L = t["depth"] * speeds / C
    return np.exp(-1j * (kx * x[:, None] + kz * (L[:, None, None, None] - z[:, None])))


def transport(points, t, speeds):
    # Minimum-norm angular coefficients in a finite cone at the reference speed.
    mu = np.linspace(-0.48, 0.48, 81)
    U = spectrum(points, t, np.r_[C, speeds], mu)
    return U[1:] @ np.linalg.pinv(U[0], rcond=1e-8)


def operators(t, speeds):
    w = 2 * np.pi * t["freq"][:, None, None]
    tau = times(t, np.zeros(1), np.zeros(1))[..., 0]
    phase = np.exp(1j * w * tau).reshape(3, 32)
    R = transport(t["rx"], t, speeds)
    ang = t["ang"]
    if len(ang):
        # The plane-wave steering fixes horizontal slowness in seconds/metre.
        sn = np.sin(ang) * speeds[:, None] / C
        dz = t["depth"] * (np.sqrt(1 - sn**2) - np.cos(ang)) / C
        T = np.eye(4) * np.exp(-1j * w * dz[:, None, :, None])
    else:
        T = transport(t["tx"], t, speeds)
    U = (R[:, :, :, None, :, None] * T[:, :, None, :, None, :]).reshape(
        len(speeds), 3, 32, 32
    )
    U = U * phase[:, :, None] * phase[:, None, :].conj()
    dt = delays(
        t["rx"],
        t["tx"],
        t["center"],
        t["normal"],
        t["depth"],
        speeds,
        ang if len(ang) else None,
    )
    ray = np.exp(-1j * w * (dt.transpose(0, 2, 1)[:, None] - tau)).reshape(
        len(speeds), 3, 32
    )
    return U, ray


def geometry(key):
    with np.load(Path("native") / (key + "field.npz")) as src:
        return [
            {
                s: src[s][i, 0]
                for s in ["tx", "rx", "ang", "center", "normal", "depth", "freq"]
            }
            for i in range(24)
        ]


def empirical(Y, f):
    z = Y.reshape(-1, 3, 32).transpose(1, 2, 0)
    W = np.tile(np.stack([weights(f, x) for x in f]), (1, len(Y))) / len(Y)
    return (z[None] * W[:, None, None]) @ adj(z)


def law(S, U):
    A = U @ S @ adj(U)
    # Condition on band power to avoid favouring attenuation by the finite basis.
    return (
        0.9 * np.eye(32)
        + 0.1
        * A
        * (np.trace(S, axis1=-2, axis2=-1).real / np.trace(A, axis1=-2, axis2=-1).real)[
            ..., None, None
        ]
    )


def posterior(K):
    P = np.linalg.inv(K)
    base = -np.linalg.slogdet(K)[1].sum((1, 2)) - 0.5 * ((SPEED - C) / 40) ** 2

    def score(y):
        d = np.einsum("dbfi,sbfij,dbfj->ds", y.conj(), P, y, optimize=True).real
        return softmax(base - d, axis=1)

    return score


def predict(K, y, p):
    A = K[..., I[:, None], I]
    B = K[..., J[:, None], I]
    W = B @ np.linalg.inv(A)
    V = K[..., J[:, None], J] - W @ adj(B)
    mu = (W @ y[..., I, None])[..., 0]
    ref = y[..., J]
    r = ref - mu
    dev = np.einsum("sbfi,sbfij,sbfj->sbf", r.conj(), np.linalg.inv(V), r).real
    gain = ((abs(ref) ** 2).sum(-1) - dev - np.linalg.slogdet(V)[1]).sum(2)
    # A mixture of conditional densities, scored separately in each region.
    mean = np.einsum("s,sbfi->bfi", p, mu)
    return dict(
        gain=float(
            np.mean(logsumexp(gain + np.log(p.clip(1e-300))[:, None], axis=0)) / 48
        ),
        nmse=float(
            np.mean((abs(ref - mean) ** 2).sum((1, 2)) / (abs(ref) ** 2).sum((1, 2)))
        ),
    )


def evaluate(K, y, ray, wave):
    A = K[..., I[:, None], I]
    score = posterior(A)
    p = score(y[None, ..., I])[0]
    mean = float(p @ SPEED)
    out = dict(
        **predict(K, y, p),
        mean=mean,
        sd=float(np.sqrt(p @ (SPEED - mean) ** 2)),
        posterior=p.tolist()
    )
    # Same standard normal draws at both speeds. The matched check includes
    # residual noise and uses the model's normalized units without rescaling.
    e = cn(np.random.default_rng(905), (64, *y[..., I].shape, 1))
    response = []
    injected = []
    diffracted = []
    for i in [BASE - 2, BASE + 2]:
        draws = (np.linalg.cholesky(A[i]) @ e)[..., 0]
        response.append(score(draws) @ SPEED)
        injected.append(float((score((y * ray[i])[None, ..., I]) @ SPEED)[0]))
        # Separate sensitivity diagnostic, outside prediction. Transform all
        # emissions before masking because the wave operator mixes channels.
        z = (wave[i] @ y[..., None])[..., 0][..., I]
        z /= np.sqrt(np.mean(abs(z) ** 2, -1, keepdims=True))
        diffracted.append(float((score(z[None]) @ SPEED)[0]))
    out["wave_injection"] = (diffracted[1] - diffracted[0]) / 40
    out["matched"] = float(np.mean(response[1] - response[0]) / 40)
    out["rotated"] = (injected[1] - injected[0]) / 40
    out["means"] = injected
    return out


def run():
    ref = json.loads((OUT / "matrix_field.json").read_text())["files"]
    out = {}
    for name, records in ref.items():
        group = out[name] = {}
        data = [read(k) for k in records]
        Y = np.stack([x[0] for x in data]).reshape(len(data), 24, 3, 32)
        f = data[0][1]
        tiles = geometry(next(iter(records)))
        U, ray = [
            np.stack(x, axis=1) for x in zip(*(operators(t, SPEED) for t in tiles))
        ]
        assert np.allclose(U[BASE], np.eye(32), atol=1.0e-7)
        assert np.allclose(ray[BASE], 1)
        for i, k in enumerate(records):
            assert all(
                np.allclose(a[s], b[s]) for a, b in zip(tiles, geometry(k)) for s in a
            )
            S = empirical(np.delete(Y, i, axis=0), f)
            nominal = 0.9 * np.eye(32) + 0.1 * S
            base = predict(nominal[None], Y[i], np.ones(1))
            np.testing.assert_allclose(
                base["gain"], records[k]["Fixed"]["gain"], atol=1e-7
            )
            item = group[k] = dict(Fixed=base)
            for tag, A in [("Ray", ray[..., None] * np.eye(32)), ("Wave", U)]:
                item[tag] = evaluate(law(S, A), Y[i], ray, U)
            print(
                k,
                base["gain"],
                item["Wave"]["gain"],
                item["Wave"]["matched"],
                flush=True,
            )
    (OUT / "wave_field.json").write_text(
        json.dumps(dict(speeds=SPEED.tolist(), files=out), allow_nan=False)
    )
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(zip(TAGS, ["#8993a5", "#be6b2e", "#00786c"])):
        for a, k in zip(ax, ["gain", "matched", "rotated", "wave_injection"]):
            if k != "gain" and tag == "Fixed":
                continue
            for i, rows in enumerate(out.values()):
                v = [
                    r[tag][k] - (r["Fixed"]["gain"] if k == "gain" else 0)
                    for r in rows.values()
                ]
                x = i + 0.21 * (j - (1 if k == "gain" else 1.5))
                a.scatter(np.full(len(v), x), v, s=18, color=c, alpha=0.45)
                a.scatter(
                    x,
                    np.mean(v),
                    color=c,
                    marker="_",
                    s=200,
                    linewidths=3,
                    label=tag if i == 0 else None,
                )
    for a, title in zip(
        ax,
        [
            "Δ Log gain (nats/sample)",
            "Matched response",
            "Ray perturbation",
            "Wave perturbation",
        ],
    ):
        a.set(xticks=range(3), xticklabels=["UNC", "Stanford", "Waterloo"])
        if a is not ax[0]:
            a.axhline(1, ls="--", color="grey", lw=0.8)
        a.axhline(0, color="grey", lw=0.8)
        a.set_title(title, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "wave_field.png", dpi=165)


if __name__ == "__main__":
    run()
