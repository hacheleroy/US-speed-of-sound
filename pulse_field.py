"""Predict unseen emissions with a spatial scattering layer and finite pulses."""

import sys, json
import numpy as np
from cross_band import adj, OUT
import matplotlib.pyplot as plt

C = 1540.0
METHODS = ["Line9", "Line41", "Layer", "Short", "Long", "Wide"]


def geometry(tx, rx, center, normal, depth, freq, angles, y, seed):
    return [
        dict(
            tx=tx,
            rx=rx,
            center=center,
            normal=normal,
            depth=depth,
            freq=freq,
            ang=np.array([]) if angles is None else angles,
            y=y.reshape(3, 8, 4),
        )
    ], None


def extract():
    from speckle_rf import run, UNC, EXTERNAL

    for k in UNC + list(EXTERNAL):
        run(k, geometry, "field", hold_tx=True)


def times(tile, lat, axial):
    # Local tangent and axial coordinates, both in metres.
    n = tile["normal"]
    q = (
        tile["center"]
        + (tile["depth"] + axial[:, None]) * n
        + lat[:, None] * np.array([n[1], -n[0]])
    )
    rx = np.linalg.norm(tile["rx"][:, None] - q, axis=-1)
    if len(tile["ang"]):
        a = tile["ang"]
        tx = np.stack([np.sin(a), np.cos(a)], 1) @ q.T
    else:
        tx = np.linalg.norm(tile["tx"][:, None] - q, axis=-1)
    return (rx[:, None] + tx[None]) / C


def impulse(f, delta, cycles):
    # Continuous four-microsecond Hann gate, centered on the nominal echo.
    # Integrate the modulated Gaussian on a 10 ns grid, then interpolate
    # as a function of propagation offset from the center of the gate.
    if cycles == 0:
        return np.broadcast_to(
            np.where(abs(delta) < 2e-6, np.cos(np.pi * delta / 4e-6) ** 2, 0),
            (3, *delta.shape),
        )
    t = np.linspace(-2e-6, 2e-6, 401)
    u = np.linspace(-4e-6, 4e-6, 1601)
    sigma = cycles / (2 * np.sqrt(2 * np.log(2)) * f[1])
    a = np.exp(-0.5 * ((t[None] - u[:, None]) / sigma) ** 2)
    a *= np.hanning(len(t))[None] * 1e-8 / (sigma * np.sqrt(2 * np.pi))
    z = np.exp(-2j * np.pi * (f - f[1])[:, None] * t) @ a.T
    z *= np.exp(2j * np.pi * (f - f[1])[:, None] * u)
    return np.stack([np.interp(delta, u, row, left=0, right=0) for row in z])


def operator(tile, name, g=None):
    if g is None:
        w = 0.22 if name == "Wide" else 0.06
        x = np.linspace(-w, w, 9 if name == "Line9" else 41) * tile["depth"]
        z = (
            np.array([0.0])
            if name.startswith("Line")
            else np.linspace(-0.0014, 0.0014, 33)
        )
        lat, ax = [r.ravel() for r in np.meshgrid(x, z)]
    else:
        lat = g.uniform(-0.06, 0.06, 768) * tile["depth"]
        ax = g.uniform(-0.0014, 0.0014, 768)
    tau = times(tile, lat, ax)
    f = tile["freq"]
    A = np.exp(-2j * np.pi * f[:, None, None, None] * tau[None])
    if not name.startswith("Line"):
        offset = tau - times(tile, np.zeros(1), np.zeros(1))
        A *= impulse(
            f,
            offset,
            {"Layer": 0, "Short": 1, "Long": 3, "Wide": 1, "Truth": 1.5}[name],
        )
    # Normalize at the middle frequency using only the two observed emissions.
    return A / np.sqrt(np.mean(np.sum(abs(A[1, :, :2]) ** 2, -1)))


def blocks(A):
    a, b = [part.reshape(48, -1) for part in np.split(A, 2, axis=2)]
    return a @ adj(a), b @ adj(a)


def conditional(K, B, x, noise):
    M = K + noise * np.eye(48)
    coef = np.linalg.solve(M, x[..., None])[..., 0]
    energy = (x.conj() * coef).real.sum(-1).clip(1e-30)
    nll = np.linalg.slogdet(M)[1] + 48 * np.log(energy / 48)
    return (B @ coef[..., None])[..., 0], nll


def predict(kernels, x):
    # Select one model per acquisition using the observed transmissions alone.
    table = {}
    for name, (K, B) in kernels.items():
        for noise in [0.01, 0.12, 1.0, 10.0, 100.0]:
            p, ll = conditional(K, B, x, noise)
            table[name, noise] = (p, float(ll.mean()))
    result = {}
    for method in METHODS + ["Select", "Noise"]:
        if method in METHODS:
            key = method, 0.12
        else:
            key = min(
                (k for k in table if method == "Noise" or k[1] == 0.12),
                key=lambda k: table[k][1],
            )
        result[method] = (*table[key], *key)
    return result


def evaluate(kernels, y):
    x, ref = [r.reshape(len(y), -1) for r in np.split(y, 2, axis=3)]
    result = {}
    for tag, (p, nll, name, noise) in predict(kernels, x).items():
        power = lambda a: np.sum(abs(a) ** 2, axis=1)
        err = power(p - ref) / power(ref).clip(1e-20)
        result[tag] = dict(
            nmse=float(err.mean()),
            power=float(power(p).sum() / power(ref).sum()),
            correlation=float(
                np.vdot(ref, p).real
                / max(np.linalg.norm(p) * np.linalg.norm(ref), 1e-20)
            ),
            model=name,
            noise=noise,
            nll=nll,
            tiles=err.tolist(),
        )
    return result


def study():
    from speckle_rf import DIR, UNC, EXTERNAL

    keys = UNC + list(EXTERNAL)
    res = {"files": {}, "groups": {}}
    for i, k in enumerate(keys):
        g = np.random.default_rng(6250 + i)
        with np.load(DIR / (k + "field.npz")) as x:
            tiles = [
                {
                    name: x[name][j, 0]
                    for name in [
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
                for j in range(24)
            ]
        kernels = {
            name: tuple(map(np.stack, zip(*(blocks(operator(t, name)) for t in tiles))))
            for name in METHODS
        }

        def cn(shape):
            return (g.normal(size=shape) + 1j * g.normal(size=shape)) / np.sqrt(2)

        y = np.stack([operator(t, "Truth", g) @ cn(768) for t in tiles]) + 0.1 * cn(
            (24, 3, 8, 4)
        )
        row = {
            "native": evaluate(kernels, np.stack([t["y"] for t in tiles])),
            "simulation": evaluate(kernels, y),
        }
        res["files"][k] = row
        print(k, [round(v["nmse"], 4) for v in row["native"].values()], flush=True)
    for group, ids in [
        ("Simulation", keys),
        ("UNC", UNC),
        ("Stanford", keys[8:11]),
        ("Waterloo", keys[11:]),
    ]:
        rows = [
            res["files"][k]["simulation" if group == "Simulation" else "native"]
            for k in ids
        ]
        res["groups"][group] = {
            m: {
                a: float(np.mean([r[m][a] for r in rows]))
                for a in ("nmse", "power", "correlation")
            }
            for m in rows[0]
        }
    (OUT / "pulse_field.json").write_text(json.dumps(res, allow_nan=False, indent=1))
    plot(res)


def plot(res):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    groups = list(res["groups"].values())
    colors = [
        "#395471",
        "#678499",
        "#cc803f",
        "#008474",
        "#793b65",
        "#949666",
        "#7965a8",
        "#989898",
    ]
    for i, (tag, c) in enumerate(zip(groups[0], colors)):
        ax[0].barh(i, groups[0][tag]["nmse"], color=c)
        for j, key in enumerate(["nmse", "correlation"]):
            ax[j + 1].bar(
                np.arange(3) + 0.11 * (i - 3.5),
                [g[tag][key] for g in groups[1:]],
                width=0.105,
                color=c,
            )
    ax[0].set(yticks=range(8), yticklabels=list(groups[0]), xlabel="Test NMSE")
    ax[0].invert_yaxis()
    for a in ax[1:]:
        a.set(xticks=range(3), xticklabels=["UNC", "Stanford", "Waterloo"])
    ax[1].axhline(1, lw=0.8, color="k")
    ax[2].axhline(0, lw=0.8, color="k")
    for a, t in zip(
        ax,
        [
            "A   Off-grid scatterers",
            "B   Native test NMSE",
            "C   Normalized real overlap",
        ],
    ):
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(t, weight="bold", loc="left", fontsize=11)
    fig.savefig(OUT / "pulse_field.png", dpi=165)


if __name__ == "__main__":
    if "--cached" not in sys.argv:
        extract()
    study()
