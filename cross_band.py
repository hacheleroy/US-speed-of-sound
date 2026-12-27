"""Shared spectrum, reflectivity and centered receive phase on disjoint transmissions."""

import sys, json
import numpy as np
import matplotlib.pyplot as plt
from speckle_model import operator, adj
from continuous_echo import OUT

METHODS = ["Independent", "Shared", "Response", "Delay", "Phase"]
RIDGE = 0.12


def collect(tx, rx, center, normal, depth, freq, angles, y, seed):
    # Nine lateral scatterers from the same single-scattering operator at 1540 m/s.
    A = operator(tx, rx, center, normal, depth, freq, 0.06, np.array([1540.0]), angles)[
        0, ..., ::5
    ] * np.sqrt(41 / 9)
    return [dict(A=A.reshape(3, 8, 4, 9), Y=y.reshape(3, 8, 4), freq=freq)], None


def response(f, h, t, kind):
    # t in ns, or in radians at the middle bin for the frequency-flat phase control.
    scale = np.ones_like(f) if kind == "Phase" else 2 * np.pi * f * 1e-9
    return h[None, :, None, None] * np.exp(
        -1j * scale[None, :, None, None] * t[:, None, :, None]
    )


def reconstruct(A, y, ridge=RIDGE):
    return np.linalg.solve(
        adj(A) @ A + ridge * np.eye(A.shape[-1]), adj(A) @ y[..., None]
    )[..., 0]


def field(A, rho):
    return np.einsum("nfijk,nk->nfij", A, rho)


def fit(A, y, f, kind, steps=16):
    # No held transmissions in the fit. Scales come only from the input.
    n, nb, nr, nt, d = A.shape
    assert y.shape == (n, nb, nr, nt)
    h = np.ones(nb, complex)
    t = np.zeros((n, nr))
    if kind == "Independent":
        rho = reconstruct(A.reshape(n, nb, -1, d), y.reshape(n, nb, -1))
        return rho, h, t

    def solve():
        a = A * response(f, h, t, kind)[..., None]
        return reconstruct(a.reshape(n, -1, d), y.reshape(n, -1))

    if kind == "Shared":
        return solve(), h, t
    scale = np.ones(nb) if kind == "Phase" else 2 * np.pi * f * 1e-9
    for _ in range(steps):
        rho = solve()
        v = field(A, rho)
        u = v * response(f, np.ones_like(h), t, kind)
        z = (u.conj() * y).sum((0, 2, 3)) / (abs(u) ** 2).sum((0, 2, 3)).clip(min=1e-16)
        # A common complex factor belongs to rho. Pin the central response.
        h = z / z[1] if abs(z[1]) > 1e-12 else np.ones(nb, complex)
        h = h / np.maximum(1, abs(h) / 4)
        if kind in ("Delay", "Phase"):
            p = u * h[None, :, None, None]
            deriv = -1j * scale[None, :, None, None] * p
            update = (deriv.conj() * (y - p)).real.sum((1, 3)) / (abs(deriv) ** 2).sum(
                (1, 3)
            ).clip(min=1e-16)
            limit = 0.4 if kind == "Phase" else 12.0
            t += 0.75 * np.clip(update, -limit, limit)
            t -= t.mean(1, keepdims=True)
    return solve(), h, t


def forecast(A, fit_result, f, kind):
    rho, h, t = fit_result
    if kind == "Independent":
        return np.einsum("nfijk,nfk->nfij", A, rho)
    return field(A, rho) * response(f, h, t, kind)


def synthetic(A, f, seed, null=False, independent=False):
    rng = np.random.default_rng(seed)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    rho = cn((len(A), A.shape[-1]))
    t = rng.normal(size=(len(A), A.shape[2]))
    t -= t.mean(1, keepdims=True)
    t *= 18 / np.sqrt(np.mean(t**2))
    h = np.array([0.75 * np.exp(0.45j), 1.0, 0.65 * np.exp(-0.35j)])
    y = forecast(A, (rho, h, t), f, "Delay")
    noise = 0.1 * cn(y.shape)
    if null:
        t.fill(0)
        y = forecast(A, (rho, h, t), f, "Delay")
        if independent:
            per_band = cn((len(A), 3, A.shape[-1]))
            y = np.einsum("nfijk,nfk->nfij", A, per_band) * h[None, :, None, None]
    return y + noise, (rho, h, t) if not independent else None


def assess(A, Y, f, truth=None):
    scale = np.sqrt(np.mean(abs(Y[:, :, :, :2]) ** 2, (1, 2, 3), keepdims=True)).clip(
        min=1e-12
    )
    y = Y / scale

    def err(p, q):
        return (abs(p - q) ** 2).sum((1, 2, 3)) / (abs(q) ** 2).sum((1, 2, 3)).clip(
            min=1e-24
        )

    res = {}
    for name in METHODS:
        model = fit(A[:, :, :, :2], y[:, :, :, :2], f, name)
        p = forecast(A, model, f, name)
        rho, h, t = model
        test = err(p[:, :, :, 2:], y[:, :, :, 2:])
        r = dict(
            train=err(p[:, :, :, :2], y[:, :, :, :2]).mean(),
            test=test.mean(),
            center_bin=err(p[:, 1:2, :, 2:], y[:, 1:2, :, 2:]).mean(),
            spectrum=np.stack((h.real, h.imag), -1).tolist(),
            spread=np.sqrt(np.mean(t * t)),
        )
        if name == "Delay":
            r["per_tile"] = test.tolist()
            if truth is not None:
                x, g, d = truth
                r.update(
                    delay_rmse=np.sqrt(np.mean((t - d) ** 2)),
                    response_error=np.linalg.norm(h - g) / np.linalg.norm(g),
                    reflectivity_error=np.linalg.norm(rho * scale.reshape(-1, 1) - x)
                    / np.linalg.norm(x),
                )
        res[name] = r
    return res


def main(replay=True):
    from speckle_rf import DIR, UNC, EXTERNAL, run

    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    res = dict(files={}, groups={})
    for i, key in enumerate(UNC + list(EXTERNAL)):
        if replay:
            run(key, collect, "bands", hold_tx=True)
        a = np.load(DIR / (key + "bands.npz"))
        A, Y, f = [a[x][:, 0] for x in ["A", "Y", "freq"]]
        assert np.allclose(f, f[0])
        f = f[0]
        z, truth = synthetic(A, f, 12043 + i)
        controls = []
        for independent in [False, True]:
            v, _ = synthetic(A, f, 12043 + i, True, independent)
            control = assess(A, v, f)
            controls.append(
                [
                    control["Delay"]["spread"],
                    control["Delay"]["test"],
                    control["Independent"]["test"],
                ]
            )
        res["files"][key] = dict(
            null_controls=controls,
            native=assess(A, Y, f),
            synthetic=assess(A, z, f, truth),
            hz=f.tolist(),
        )
    res["null_order"] = ["shared zero delay", "independent zero delay"]
    res["null_metrics"] = ["fitted rms ns", "delay NMSE", "independent NMSE"]
    res["null_means"] = np.mean(
        [v["null_controls"] for v in res["files"].values()], axis=0
    ).tolist()
    print(res["null_means"])
    for group, keys in {"Synthetic": UNC + list(EXTERNAL), **groups}.items():
        kind = "synthetic" if group == "Synthetic" else "native"
        rows = [res["files"][key][kind] for key in keys]
        r = {}
        for name in METHODS:
            r[name] = {
                k: np.mean([row[name][k] for row in rows])
                for k in rows[0][name]
                if k not in ["spectrum", "per_tile"]
            }
        r["wins_delay_vs_response"] = int(
            sum(row["Delay"]["test"] < row["Response"]["test"] for row in rows)
        )
        res["groups"][group] = r
        print(group, r, flush=True)
    (OUT / "cross_band.json").write_text(
        json.dumps(res, allow_nan=False, indent=1) + "\n"
    )
    plot(res)


def plot(res):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.7), layout="constrained")
    groups = res["groups"]
    colors = ["#31516e", "#ae6d37", "#7f5280", "#008378", "#8895a3"]
    for j, k in enumerate(["train", "test"]):
        for i, (name, c) in enumerate(zip(METHODS, colors)):
            y = [row[name][k] for row in groups.values()]
            ax[j].bar(np.arange(4) + 0.16 * (i - 2), y, width=0.15, label=name, color=c)
        ax[j].set(
            xticks=range(4),
            xticklabels=["Sim.", "UNC", "Stanford", "Waterloo"],
            ylabel="Spectral NMSE",
            yscale="log",
        )
        ax[j].axhline(1, color="black", lw=1)
    ax[0].legend(
        fontsize=7,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        frameon=False,
    )
    for group, c in zip(["UNC", "Stanford", "Waterloo"], colors[:3]):
        rows = [
            v["native"]
            for k, v in res["files"].items()
            if (
                "UNC"
                if k.isnumeric()
                else "Stanford" if k.startswith("S") else "Waterloo"
            )
            == group
        ]
        ax[2].scatter(
            [v["Delay"]["spread"] for v in rows],
            [v["Response"]["test"] - v["Delay"]["test"] for v in rows],
            color=c,
            label=group,
        )
    ax[2].axhline(0, color="black", lw=1)
    ax[2].set(xlabel="Fitted delay RMS (ns)", ylabel="Test NMSE reduction")
    ax[2].legend(frameon=False, fontsize=8)
    for a, title in zip(
        ax,
        [
            "A   Two fitted transmissions",
            "B   Two unseen transmissions",
            "C   Value of relative delays",
        ],
    ):
        a.set_title(title, loc="left", fontsize=11, weight="bold")
        a.spines[["right", "top"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.savefig(OUT / "cross_band.png", dpi=165)


if __name__ == "__main__":
    main("--cached" not in sys.argv)
