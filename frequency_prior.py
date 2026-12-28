"""Fit complex scatterer spectra by file and audit the resulting speed information."""

import json
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from complex_screen import tile, screen, infer, OUT
from reflectivity_information import design, eliminate
from spectral_prior import TRAIN, TEST

TAGS = ["Diagonal", "Learned", "Locked"]
TRI = np.tril_indices(3, -1)


def adj(a):
    return a.conj().swapaxes(-1, -2)


def prior(x):
    L = np.diag(np.exp(x[:3])).astype(complex)
    L[TRI] = x[3:6] + 1j * x[6:9]
    return L, np.exp(x[9:])


def covariance(gram, q, noise):
    return gram * np.kron(q, np.ones((32, 32))) + np.diag(np.repeat(noise, 32))


def objective(x, gram, S):
    L, noise = prior(x)
    K = covariance(gram, L @ adj(L), noise)
    P = np.linalg.inv(K)
    val = (np.linalg.slogdet(K)[1] + np.einsum("bij,bji->b", P, S).real).mean()
    H = P - P @ S @ P
    G = (H * gram.conj()).mean(0).reshape(3, 32, 3, 32).sum((1, 3))
    D = 2 * G @ L
    diag = np.diag(H.mean(0)).real.reshape(3, 32).sum(1)
    grad = np.r_[
        D.diagonal().real * L.diagonal().real, D[TRI].real, D[TRI].imag, diag * noise
    ]
    return val, grad


def fit(gram, fields):
    # Training files have identical acquisition geometry within each family.
    S = (fields[..., None] * fields[..., None, :].conj()).mean(0)
    x = np.r_[np.full(3, np.log(0.3)), np.zeros(6), np.full(3, np.log(0.9))]
    sol = minimize(
        objective,
        x,
        args=(gram, S),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-5.0, 1.0)] * 3 + [(-2.0, 2.0)] * 6 + [(-4.0, 1.0)] * 3,
        options=dict(ftol=1.0e-9, maxiter=120),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    L, noise = prior(sol.x)
    return L @ adj(L), noise, sol.nit


def fisher(K, J):
    # K(b)=D(-Jb) K D(-Jb)^H. Proper complex Gaussian covariance Fisher.
    F = 2 * ((np.linalg.inv(K) * adj(K).conj()).real - np.eye(K.shape[-1]))
    return np.sum(adj(J) @ F @ J, axis=0)


def conditional(K, y):
    a = K[:, TRAIN[:, None], TRAIN]
    b = K[:, TEST[:, None], TRAIN]
    s = K[:, TEST[:, None], TEST]
    w = b @ np.linalg.inv(a)
    c = s - w @ adj(b)
    ref = y[:, TEST]
    err = ref - (w @ y[:, TRAIN, None])[..., 0]
    dev = np.einsum("bi,bij,bj->b", err.conj(), np.linalg.inv(c), err).real
    power = (abs(ref) ** 2).sum(1)
    return dict(
        gain=float(np.mean((power - dev - np.linalg.slogdet(c)[1]) / len(TEST))),
        nmse=float(np.mean((abs(err) ** 2).sum(1) / power)),
    )


def audit(K, y, J):
    stats = conditional(K, y)
    for label, idx in [("two", TRAIN), ("four", np.arange(96))]:
        a = K[:, idx[:, None], idx]
        z = y[:, idx]
        g = J[:, idx]
        H = fisher(a, g)
        E = eliminate(H)
        info = np.trace(E) / len(y) / 1600.0
        P = np.linalg.inv(a)[:, None]

        # Fit to unmodified and perturbed data independently from the same origin.
        def solve(delta):
            phase = delta * g[..., : len(y)].sum(-1) / 40.0
            return infer((z * np.exp(-1j * phase))[:, None], P, g[:, None], "Joint")

        base = solve(0)
        shifts = [float(40 * np.mean((solve(d) - base)[:-4])) for d in (-40, -5, 5, 40)]
        stats[label] = dict(
            info=float(info),
            response=shifts,
            slope=(shifts[2] - shifts[1]) / 10.0,
            wide=(shifts[3] - shifts[0]) / 80.0,
        )
    return stats


def matched(m, q, noise, J, seed, draws=16):
    # Generate reflectivity at the 39 sites, then propagate it through each band.
    rng = np.random.default_rng(seed)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    L = np.linalg.cholesky(q)
    K = covariance(m @ adj(m), q, noise)
    P = np.linalg.inv(K)[:, None]
    phase = 5 * J[..., : len(m)].sum(-1) / 40.0
    response = []
    for _ in range(draws):
        rho = L @ cn((len(m), 3, m.shape[-1]))
        y = np.einsum("bfij,bfj->bfi", m.reshape(len(m), 3, 32, -1), rho)
        y += np.sqrt(noise)[None, :, None] * cn(y.shape)
        estimates = [
            infer(
                (y.reshape(len(m), 96) * np.exp(-1j * sign * phase))[:, None],
                P,
                J[:, None],
                "Joint",
            )
            for sign in (-1, 1)
        ]
        response.append(float(4 * np.mean((estimates[1] - estimates[0])[:-4])))
    return response


def read(key, folder):
    with np.load(folder / (key + "field.npz")) as src:
        tiles = [
            {
                s: src[s][i, 0]
                for s in ["tx", "rx", "ang", "center", "normal", "depth", "freq", "y"]
            }
            for i in range(24)
        ]
    rows = [tile(t) for t in tiles]
    m = np.stack([design(t).reshape(96, -1) for t in tiles])
    return np.stack([r["y"].ravel() for r in rows]), m, screen(rows).reshape(24, 96, 28)


def run():
    from speckle_rf import DIR

    files = json.loads((OUT / "local_spectrum.json").read_text())["files"]
    out = {}
    for name, records in files.items():
        fields = []
        for key in records:
            y, m, J = read(key, DIR)
            if fields:
                assert np.allclose(m, m0) and np.allclose(J, J0)
            else:
                m0, J0 = m, J
            fields.append(y)
        gram = m @ adj(m)
        sub = out[name] = {}
        for i, key in enumerate(records):
            q, noise, it = fit(gram, np.delete(np.asarray(fields), i, axis=0))
            sd = np.sqrt(np.diag(q).real)
            item = sub[key] = dict(
                real=q.real.tolist(),
                imag=q.imag.tolist(),
                noise=noise.tolist(),
                iterations=it,
                coherence=float(np.mean(abs(q[TRI] / np.outer(sd, sd)[TRI]))),
            )
            for tag, Q in zip(TAGS, [np.diag(np.diag(q)), q, np.outer(sd, sd)]):
                item[tag] = audit(covariance(gram, Q, noise), fields[i], J)
            item["matched"] = matched(m, q, noise, J, 8460 + sum(map(ord, key)))
            print(name, key, it, item["coherence"], item["Learned"], flush=True)
    (OUT / "frequency_prior.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(zip(TAGS, ["#667888", "#007c70", "#b36538"])):
        for i, (name, files) in enumerate(out.items()):
            v = [a[tag] for a in files.values()]
            for a, x in zip(
                ax,
                [
                    [r["gain"] for r in v],
                    [r["four"]["info"] for r in v],
                    [r["four"]["slope"] for r in v],
                ],
            ):
                a.bar(
                    i + 0.24 * (j - 1),
                    np.mean(x),
                    0.22,
                    color=c,
                    label=tag if i == 0 else None,
                )
    for a, title, unit in zip(
        ax,
        ["A   Hidden emissions", "B   Four emissions", "C   Injected ±5 m/s"],
        ["Gain (nats/sample)", "Mean Fisher diagonal (s²/m²)", "Recovered fraction"],
    ):
        a.set(xticks=range(3), xticklabels=list(out), ylabel=unit)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
        a.axhline(0, color="#687887", lw=0.8)
    ax[2].axhline(1, ls=":", color="#687887")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "frequency_prior.png", dpi=165)


if __name__ == "__main__":
    run()
