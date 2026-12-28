"""Which phase perturbations survive elimination of a local scattering layer?"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pulse_field import times, impulse, OUT, C

MODES = ["Common", "Tilt", "Bowl", "Ripple"]
CASES = ["Center", "TwoTx", "Shared", "FreeBands", "Thick", "NoShift"]


def atoms(tile, x, z):
    t = times(tile, x, z)
    dt = t - times(tile, np.zeros(1), np.zeros(1))
    f = tile["freq"]
    return np.exp(-2j * np.pi * f[:, None, None, None] * t[None]) * impulse(f, dt, 1.5)


def design(tile, nx, nz):
    x, z = np.meshgrid(
        np.linspace(-0.06, 0.06, nx) * tile["depth"], np.linspace(-0.0012, 0.0012, nz)
    )
    return atoms(tile, x.ravel(), z.ravel())


def screens(tile):
    # First-order phase of lateral and axial translations at the nominal focus.
    u = np.array([1.0e-7])
    h = np.zeros(1)

    def derivative(x, z):
        return ((times(tile, x, z) - times(tile, -x, -z)) * C / (2 * u))[..., 0]

    dx, dz = derivative(u, h), derivative(h, u)
    n = tile["normal"]
    p = tile["center"] + tile["depth"] * n
    tangent = np.array([n[1], -n[0]])
    r = p - tile["rx"]
    sr = (r @ tangent) / np.linalg.norm(r, axis=1)
    st = dx[0] - sr[0]

    def pair(fun):
        return fun(sr)[:, None] + fun(st)[None]

    def norm(a):
        a = a - a.mean()
        return a / np.sqrt(np.mean(a * a))

    modes = np.stack(
        [
            np.ones_like(dx),
            norm(dx),
            norm(pair(lambda s: s**2)),
            norm(pair(lambda s: np.sin(5 * np.pi * s))),
        ],
        -1,
    )
    return modes, np.stack([dx, dz], -1)


def basis(a):
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    return u[:, s > s[0] * 1.0e-6]


def project(u, x):
    return x - u @ (u.conj().T @ x)


def energy(z):
    return (abs(z) ** 2).sum(0)


def diagnostic(tile, rng):
    z = tile["y"]
    z = z / np.sqrt(np.mean(abs(z) ** 2))
    thin = design(tile, 13, 3)
    thick = design(tile, 17, 7)
    modes, shift = screens(tile)
    omega = -2j * np.pi * tile["freq"][:, None, None, None] * 1e-9
    jac = omega * z[..., None] * modes[None]
    translation = omega * z[..., None] * shift[None]
    gain = z[..., None] * np.eye(3)[:, None, None, :]
    # Paired differential controls on the observed field. New scatterers are off-grid.
    a = atoms(
        tile,
        rng.uniform(-0.06, 0.06, 72) * tile["depth"],
        rng.uniform(-0.0012, 0.0012, 72),
    )

    def cn(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    mix = a @ cn((72, 16))
    mix *= 0.1 / np.sqrt(np.mean(abs(mix) ** 2, axis=(0, 1, 2), keepdims=True))
    noise = 0.01 * cn(mix.shape) / np.sqrt(2)
    injection = z[..., None] * np.expm1(omega * modes[None, :, :, 3:] * 2)
    result = {}
    for name in CASES:
        band = slice(1, 2) if name == "Center" else slice(None)
        tx = slice(2) if name == "TwoTx" else slice(None)

        def flat(x):
            return x[band, :, tx, :].reshape(-1, x.shape[-1])

        y = flat(z[..., None])
        j = flat(jac)
        scatter = flat(thick if name == "Thick" else thin)
        if name == "FreeBands":
            scatter = (
                scatter.reshape(3, 32, 1, -1) * np.eye(3)[:, None, :, None]
            ).reshape(96, -1)
        fit = basis(scatter)
        # Orthonormalize the scattering model before adding gain and translations.
        nuisance = basis(
            np.c_[fit, flat(gain)]
            if name == "NoShift"
            else np.c_[fit, flat(gain), flat(translation)]
        )
        residual = project(nuisance, j)
        frac = energy(residual) / energy(j)
        row = dict(
            n=len(j),
            rank=nuisance.shape[1],
            baseline=float((energy(project(fit, y)) / energy(y))[0]),
            fraction=frac.tolist(),
        )
        if name == "Shared":
            d = residual[:, 3]

            def estimate(delta):
                return (d.conj() @ flat(delta)).real / np.vdot(d, d).real

            false = estimate(noise + mix)
            clean = estimate(noise + injection)
            combined = estimate(noise + mix + injection)
            row.update(
                false_mse=float(np.mean(false**2)),
                clean_mse=float(np.mean((clean - 2) ** 2)),
                mixed_mse=float(np.mean((combined - 2) ** 2)),
            )
        result[name] = row
    return result


def run():
    from speckle_rf import DIR, UNC, EXTERNAL

    groups = dict(
        UNC=UNC,
        Stanford=[k for k in EXTERNAL if k.startswith("S")],
        Waterloo=[k for k in EXTERNAL if k.startswith("W")],
    )
    files = {}
    for keys in groups.values():
        for key in keys:
            rng = np.random.default_rng(814 + sum(map(ord, key)))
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
            rows = [
                diagnostic({k: v[j] for k, v in data.items()}, rng) for j in range(24)
            ]
            files[key] = {
                case: {
                    k: np.mean([r[case][k] for r in rows], axis=0).tolist()
                    for k in rows[0][case]
                }
                for case in CASES
            }
            print(key, flush=True)
    save(groups, files)


def save(groups, files):
    (OUT / "delay_modes.json").write_text(
        json.dumps(
            dict(groups=groups, files=files, modes=MODES), indent=1, allow_nan=False
        )
    )

    def mean(keys, case, metric):
        return np.mean([files[k][case][metric] for k in keys], axis=0)

    fig, ax = plt.subplots(1, 3, figsize=(11.8, 3.8), layout="constrained")
    colors = ["#426383", "#bf7133", "#008375"]
    for i, (g, keys) in enumerate(groups.items()):
        ax[0].bar(
            np.arange(4) + 0.24 * (i - 1),
            100 * mean(keys, "Shared", "fraction"),
            0.23,
            label=g,
            color=colors[i],
        )
        ax[1].bar(
            np.arange(5) + 0.24 * (i - 1),
            [100 * mean(keys, k, "fraction")[3] for k in CASES[:5]],
            0.23,
            color=colors[i],
        )
        ax[2].bar(
            np.arange(3) + 0.24 * (i - 1),
            [
                np.sqrt(mean(keys, "Shared", k + "_mse"))
                for k in ["clean", "false", "mixed"]
            ],
            0.23,
            color=colors[i],
        )
    ax[0].set(xticks=range(4), xticklabels=MODES, ylabel="Surviving energy (%)")
    ax[1].set(
        xticks=range(5),
        xticklabels=["1 band", "2 Tx", "Shared", "Free", "Thick"],
        ylabel="Surviving energy (%)",
    )
    ax[2].set(
        xticks=range(3),
        xticklabels=["Delay", "Scatter", "Both"],
        ylabel="Delay RMSE (ns)",
    )
    for a, title in zip(
        ax,
        ["A   Shared reflectivity", "B   Ripple sensitivity", "C   Injected changes"],
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.tick_params(labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "delay_modes.png", dpi=165)


if __name__ == "__main__":
    run()
