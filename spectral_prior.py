"""Cross-fitted complex spectral correlation and differential delay inference."""

import json
import numpy as np
import matplotlib.pyplot as plt
from delay_modes import design, screens, atoms, OUT

TAGS = ["Free", "Shared", "Learned"]
TRAIN = np.arange(96).reshape(3, 8, 4)[:, :, :2].ravel()
TEST = np.arange(96).reshape(3, 8, 4)[:, :, 2:].ravel()
TRUE = np.array(
    [[0.73 ** abs(i - j) * np.exp(0.45j * (i - j)) for j in range(3)] for i in range(3)]
)


def cn(g, shape):
    return (g.normal(size=shape) + 1j * g.normal(size=shape)) / np.sqrt(2)


def model(tile):
    a = design(tile, 13, 3).reshape(3, 32, -1)
    a /= np.sqrt(
        np.mean(np.sum(abs(a.reshape(3, 8, 4, -1)[:, :, :2]) ** 2, -1), (1, 2))
    )[:, None, None]
    return a


def normalize(y):
    z = y.reshape(3, 8, 4)
    return (
        z / np.sqrt(np.mean(abs(z[:, :, :2]) ** 2, (1, 2), keepdims=True)).clip(1e-14)
    ).reshape(3, 32)


def moments(a, y):
    # Complex least squares against each cross-band covariance block.
    u = a.reshape(3, 8, 4, -1)[:, :, :2].reshape(3, 16, -1)
    z = y.reshape(3, 8, 4)[:, :, :2].reshape(3, 16)
    H = u[:, None] @ u.conj().transpose(0, 2, 1)[None]
    obs = z[:, None, :, None] * z.conj()[None, :, None, :]
    return np.stack([(H.conj() * obs).sum((2, 3)), (abs(H) ** 2).sum((2, 3))])


def fit(stats):
    num, den = np.sum(stats, axis=0)
    q = num / den.real.clip(1e-14)
    w, u = np.linalg.eigh((q + q.conj().T) / 2)
    q = (u * w.clip(0.01)) @ u.conj().T
    scale = np.sqrt(np.diag(q).real)
    return q / scale[:, None] / scale[None, :]


def covariance(a, q):
    u = a.reshape(96, -1)
    return (u @ u.conj().T) * np.kron(q, np.ones((32, 32)))


def predict(K, x, noise):
    return K[np.ix_(TEST, TRAIN)] @ np.linalg.solve(
        K[np.ix_(TRAIN, TRAIN)] + noise * np.eye(48), x
    )


def gls(K, d, B):
    # Residualize the specified ripple against gain and translation in the inverse metric.
    u = np.linalg.solve(K, np.column_stack([d, B]))
    coef = np.linalg.lstsq(B.conj().T @ u[:, 1:], B.conj().T @ u[:, 0], rcond=1e-10)[0]
    v = u[:, 0] - u[:, 1:] @ coef
    return v / np.vdot(d, v).real


def evaluate(tile, a, y, qs, g):
    modes, shift = screens(tile)
    omega = -2j * np.pi * tile["freq"][:, None, None] * 1e-9
    z = y.reshape(3, 8, 4)
    phase = omega * modes[None, :, :, 3]
    d = (z * phase).ravel()
    B = np.c_[
        (z[..., None] * np.eye(3)[:, None, None, :]).reshape(96, 3),
        ((omega * z)[..., None] * shift[None]).reshape(96, 2),
    ]
    n = 16
    sign = np.tile([-1, 1], n // 2)
    inj = y.reshape(-1, 1) * np.expm1(phase.reshape(-1, 1) * (2 * sign))
    noise = 0.01 * cn(g, (96, n))
    # Positive control uses the fitted grid. Stress test moves all scatterers off-grid.
    a2 = atoms(
        tile, g.uniform(-0.06, 0.06, 72) * tile["depth"], g.uniform(-0.0012, 0.0012, 72)
    ).reshape(3, 32, -1)
    a2 /= np.sqrt(np.mean((abs(a2) ** 2).sum(2), axis=1))[:, None, None]

    def change(A, Q):
        rho = np.linalg.cholesky(Q) @ cn(g, (3, A.shape[-1] * n))
        return 0.1 * (A @ rho.reshape(3, A.shape[-1], n)).reshape(96, n)

    mix = dict(
        Grid=change(a, TRUE),
        OffGrid=change(a2, TRUE),
        Independent=change(a2, np.eye(3)),
    )
    result = {}
    for tag, q in qs.items():
        K = covariance(a, q)
        v = gls(0.01 * K + 0.0001 * np.eye(96), d, B)
        pred = predict(K, y.ravel()[TRAIN], 0.12)
        ref = y.ravel()[TEST]
        row = dict(nmse=float(np.sum(abs(pred - ref) ** 2) / np.sum(abs(ref) ** 2)))
        for key, m in mix.items():
            est = (v.conj() @ (inj + noise + m)).real
            row[key] = float(np.mean((est - 2 * sign) ** 2))
        result[tag] = row
    return result


def run():
    from speckle_rf import DIR, UNC, EXTERNAL

    groups = dict(
        UNC=UNC,
        Stanford=[k for k in EXTERNAL if k.startswith("S")],
        Waterloo=[k for k in EXTERNAL if k.startswith("W")],
    )
    files = {}
    for label, keys in groups.items():
        stats = {}
        controls = {}
        tiles = {}
        for key in keys:
            g = np.random.default_rng(864 + sum(map(ord, key)))
            with np.load(DIR / (key + "field.npz")) as x:
                data = {
                    k: x[k][:, 0]
                    for k in [
                        "tx",
                        "rx",
                        "center",
                        "normal",
                        "depth",
                        "freq",
                        "ang",
                        "y",
                    ]
                }
            tiles[key] = []
            stats[key] = []
            controls[key] = []
            for j in range(24):
                t = {k: v[j] for k, v in data.items()}
                a = model(t)
                y = normalize(t["y"])
                tiles[key].append((t, a, y))
                stats[key].append(moments(a, y))
                for _ in range(8):
                    rho = np.linalg.cholesky(TRUE) @ cn(g, (3, a.shape[2]))
                    sim = (a @ rho[..., None])[..., 0] + 0.1 * cn(g, y.shape)
                    controls[key].append(moments(a, normalize(sim)))
        for key in keys:

            def other(source):
                return fit([m for k in keys if k != key for m in source[k]])

            q = other(stats)
            c = other(controls)
            qs = dict(
                Free=np.eye(3),
                Shared=np.ones((3, 3)),
                Learned=q,
                Matched=c,
                Oracle=TRUE,
            )
            g = np.random.default_rng(95 + sum(map(ord, key)))
            rows = [evaluate(t, a, y, qs, g) for t, a, y in tiles[key]]

            def dump(Q):
                return [Q.real.tolist(), Q.imag.tolist()]

            files[key] = dict(q=dump(q), control=dump(c), rows=rows)
            print(key, flush=True)
    save(groups, files)


def save(groups, files):
    summary = {}
    for label, keys in groups.items():
        summary[label] = {}
        for tag in TAGS + ["Matched", "Oracle"]:
            rows = [row[tag] for k in keys for row in files[k]["rows"]]
            summary[label][tag] = {
                key: float(
                    np.mean([r[key] for r in rows]) ** (1 if key == "nmse" else 0.5)
                )
                for key in rows[0]
            }
    (OUT / "spectral_prior.json").write_text(
        json.dumps(dict(summary=summary, files=files, groups=groups), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#426383", "#bf7133", "#008375", "#82578b"]
    for i, (label, keys) in enumerate(groups.items()):
        qs = [
            np.abs(np.array(files[k]["q"][0]) + 1j * np.array(files[k]["q"][1]))
            for k in keys
        ]
        ax[0].plot(
            range(3),
            np.mean(qs, 0)[np.triu_indices(3, 1)],
            "o-",
            label=label,
            color=colors[i],
        )
    ax[0].set(
        xticks=range(3),
        xticklabels=["Low–mid", "Low–high", "Mid–high"],
        ylabel="Mean correlation magnitude",
        ylim=(0, 1),
    )
    ax[0].legend(frameon=False, fontsize=8)
    for a, metric in zip(ax[1:], ["nmse", "OffGrid"]):
        for i, k in enumerate(TAGS + ([] if metric == "nmse" else ["Matched"])):
            a.bar(
                np.arange(3) + 0.21 * (i - (1 if metric == "nmse" else 1.5)),
                [s[k][metric] for s in summary.values()],
                0.2,
                color=colors[i],
                label=k,
            )
        a.set(
            xticks=range(3),
            xticklabels=list(groups),
            ylabel="Prediction NMSE" if metric == "nmse" else "Delay RMSE (ns)",
        )
    ax[1].axhline(1, ls=":", color=".4")
    for a, title in zip(
        ax,
        [
            "A   Learned dependence",
            "B   Held-out transmissions",
            "C   Off-grid changes",
        ],
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.tick_params(labelsize=9)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(OUT / "spectral_prior.png", dpi=165)


if __name__ == "__main__":
    run()
