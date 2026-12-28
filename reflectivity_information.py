"""Local Fisher limits with an independent calibration of the scattering layer."""

import json
import numpy as np
import matplotlib.pyplot as plt
from complex_screen import tile, screen, OUT
from spectral_prior import model
from pulse_field import times

NOISE = 0.1
DRAWS = 12
LEVELS = {
    "Known": 0.0,
    "10%": 0.1,
    "30%": 0.3,
    "100%": 1.0,
    "Shared": None,
    "Free": None,
}


def design(t):
    phase = np.exp(
        2j
        * np.pi
        * t["freq"][:, None, None]
        * times(t, np.zeros(1), np.zeros(1))[..., 0]
    ).reshape(3, 32)
    return model(t) * phase[..., None]


def whiten(j, svd, tau, sigma):
    # Independent calibration error CN(0,tau^2 I). At infinity project out
    # the entire numerical column space without a ridge penalty.
    u, s = svd
    a = (
        1 / np.sqrt(1 + (tau * s / sigma) ** 2)
        if tau is not None
        else (s <= 1e-10 * s[0]).astype(float)
    )
    return (j - u @ ((1 - a)[:, None] * (u.conj().T @ j))) / sigma


def factors(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u, s


def eliminate(H):
    n = H.shape[-1] - 4
    a = H[..., :n, :n]
    b = H[..., :n, n:]
    c = H[..., n:, n:]
    return a - b @ np.linalg.pinv(c, hermitian=True) @ b.swapaxes(-1, -2)


def accumulate(m, g, y, t, noise):
    # g uses one local speed per tile (40 m/s units) and four screen coefficients.
    ix = np.arange(32).reshape(8, 4)[:, :t].ravel()
    op = m[:, ix, :].reshape(3 * len(ix), -1)
    free = (m[:, ix, None, :] * np.eye(3)[:, None, :, None]).reshape(3 * len(ix), -1)
    j = (-1j * y[:, ix, :, None] * g[:, ix, None, :]).reshape(3 * len(ix), -1)
    common = factors(op)
    separate = factors(free)
    for name, tau in LEVELS.items():
        w = whiten(j, separate if name == "Free" else common, tau, noise)
        v = w.reshape(len(w), -1, 5).transpose(1, 0, 2)
        yield 2 * (v.conj().transpose(0, 2, 1) @ v).real


def simulate(tiles, seed):
    rng = np.random.default_rng(seed)
    n = len(tiles)
    G = screen([tile(t) for t in tiles])
    F = {t: np.zeros((len(LEVELS), DRAWS, n + 4, n + 4)) for t in (2, 4)}
    for i, r in enumerate(tiles):
        m = design(r)
        z = (
            rng.standard_normal((m.shape[-1], DRAWS))
            + 1j * rng.standard_normal((m.shape[-1], DRAWS))
        ) / np.sqrt(2)
        y = m @ z
        ids = [i, *range(n, n + 4)]
        for t in F:
            F[t][:, :, np.array(ids)[:, None], ids] += np.stack(
                list(accumulate(m, G[i][..., ids], y, t, NOISE))
            )
    output = {}
    for t, H in F.items():
        out = output[t] = {}
        E = eliminate(H)
        ref = np.trace(E[0], axis1=-1, axis2=-2)
        for k, name in enumerate(LEVELS):
            L = E[k]
            vals = np.linalg.eigvalsh(L)
            ok = vals[:, 0] > 1e-10 * np.linalg.eigvalsh(E[0])[:, -1]
            ratio = np.trace(L, axis1=-1, axis2=-2) / ref
            sd = (
                40 * np.sqrt(np.diagonal(np.linalg.inv(L[ok]), axis1=1, axis2=2))
                if ok.any()
                else None
            )
            out[name] = dict(
                retained=ratio.tolist(),
                full_rank=int(ok.sum()),
                sd=None if sd is None else np.percentile(sd, [10, 50, 90]).tolist(),
            )
    return output


def run():
    from speckle_rf import DIR

    files = json.loads((OUT / "local_spectrum.json").read_text())["files"]
    output = {}
    for family, records in files.items():
        sub = output[family] = {}
        for key in records:
            with np.load(DIR / (key + "field.npz")) as src:
                tiles = [
                    {
                        s: src[s][i, 0]
                        for s in [
                            "tx",
                            "rx",
                            "ang",
                            "center",
                            "normal",
                            "depth",
                            "freq",
                            "y",
                        ]
                    }
                    for i in range(24)
                ]
            sub[key] = simulate(tiles, 991 + sum(map(ord, key)))
            print(key, sub[key][4]["Shared"]["sd"], flush=True)
    (OUT / "reflectivity_information.json").write_text(
        json.dumps(output, allow_nan=False)
    )
    plot(output)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for (name, files), c, marker in zip(
        out.items(), ["#87597e", "#b5712d", "#007d71"], "os^"
    ):
        for a, t in zip(ax[:2], [2, 4]):
            v = [np.mean([r[t][k]["retained"] for r in files.values()]) for k in LEVELS]
            a.plot(
                list(LEVELS), np.asarray(v) * 100, color=c, marker=marker, label=name
            )
            a.set(ylabel="Speed information retained (%)", ylim=(-3, 104))
        sd = [
            np.median([r[4][k]["sd"][1] for r in files.values()])
            for k in list(LEVELS)[:-1]
        ]
        ax[2].plot(list(LEVELS)[:-1], sd, color=c, marker=marker)
    ax[2].set(ylabel="Local standard deviation bound (m/s)", yscale="log")
    for a, title in zip(
        ax, ["A   Two emissions", "B   Four emissions", "C   Four emissions"]
    ):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(axis="x", labelsize=8, rotation=25)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "reflectivity_information.png", dpi=165)


if __name__ == "__main__":
    run()
