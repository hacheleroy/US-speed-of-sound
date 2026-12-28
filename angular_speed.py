"""Cross-fitted complex predictive likelihood for apparent pulse-echo speed."""

import json
import numpy as np
import matplotlib.pyplot as plt
from angular_memory import focused, direction, interpolate, C, OUT

GRID = np.arange(1380.0, 1661.0, 5.0)
BASE = int(np.where(GRID == C)[0][0])
LAGS = (1, 3)
CENTERS = (5, 7)


def delays(rx, tx, center, n, depth, speed, angles=None):
    speed = np.atleast_1d(speed)
    p = center + n * depth * (speed[:, None] / C)
    rec = np.linalg.norm(p[:, None] - rx, axis=-1)
    if angles is None:
        send = np.linalg.norm(p[:, None] - tx, axis=-1)
    else:
        # Fixed steering slowness and electronics offsets in seconds.
        sn = np.sin(angles)[None] * speed[:, None] / C
        send = p[:, 0, None] * sn + p[:, 1, None] * np.sqrt(1 - sn**2)
    return (send[:, :, None] + rec[:, None, :]) / speed[:, None, None]


def grams(z, sr, st, j, lag, plane, ir, ids):
    # z: speed x frequency x transmit x receiver. Freeze interpolation
    # and support to avoid changing which target and source samples are scored.
    sides = [j - lag, j + lag]
    delta = st[j] - st[sides]
    good = (
        (abs(sr) < 0.32)
        & (sr > sr.min() + abs(delta).max())
        & (sr < sr.max() - abs(delta).max())
    )
    if not plane:
        good &= ~np.isin(ir, ids[sides + [j]])
    assert good.any()
    mat = np.stack(
        [z[:, :, j][:, :, good]]
        + [interpolate(sr[good] + d, sr, z[:, :, a]) for a, d in zip(sides, delta)],
        -1,
    )
    g = mat.conj().swapaxes(-2, -1) @ mat
    # Fixed scale from the two input emissions only.
    scale = g[BASE, :, 1:, 1:].trace(axis1=-2, axis2=-1).real / 2
    return g / scale[None, :, None, None].clip(1e-20)


def collect(key):
    from native_focus import DIR, UNC, Cache, h5py, RADIUS, DEPTH, truth

    curved = key in UNC
    plane = key.startswith("W")
    native = []
    control = []
    rng = np.random.default_rng(59 + sum(map(ord, key)))
    with h5py.File(DIR / (key + ".h5") if curved else Cache(key)) as file:
        track = file["tracks/track_2" if key.startswith("S") else "tracks/track_0"]
        s = track["scan"]
        fs, fc = [float(s[k][()]) for k in ["sampling_frequency", "center_frequency"]]
        rx = file["probe/probe_geometry"][:, [0, 2]].astype(float)
        tx = s["transmit_origins"][:, [0, 2]].astype(float)
        init = s["initial_times"][:].astype(float)
        raw = track["data/raw_data"][0, :, :, :, 0].transpose(2, 0, 1)
        if plane:
            angles = s["polar_angles"][:].astype(float)
        f = np.fft.rfftfreq(2 * round(2e-6 * fs) + 1, 1 / fs)
        freq = np.array([f[np.argmin(abs(f - u * fc))] for u in [0.8, 1, 1.2]])
        ref = truth(track).reshape(-1).tolist() if curved else None
        if plane:
            ref = float(file["custom/through_tx_speed_of_sound"][()])
        for depth in DEPTH:
            for a in (
                np.linspace(-0.19, 0.19, 6) if curved else np.linspace(-0.008, 0.008, 6)
            ):
                n = np.array([np.sin(a), np.cos(a)]) if curved else np.array([0.0, 1.0])
                center = n * RADIUS - [0, RADIUS] if curved else np.array([a, 0])
                point = center + depth * n
                sr = direction(rx, point, n)
                st = np.sin(angles) if plane else direction(tx, point, n)
                order = np.argsort(st)
                pos = int(np.argmin(abs(st[order])))
                ids = order[pos - 5 : pos + 6]
                bias = -init[ids]
                ang = angles[ids] if plane else None
                if plane:
                    bias -= np.min(rx[:, 0, None] * np.sin(ang), axis=0) / C
                tau = delays(rx, tx[ids], center, n, depth, GRID, ang)
                delay = (tau[BASE] + bias[:, None]).T
                ir = np.where(
                    (abs(sr) < 0.78)
                    & (delay.min(1) > 2.1e-6)
                    & (delay.max(1) < raw.shape[-1] / fs - 2.1e-6)
                )[0]
                z = focused(raw[np.ix_(ir, ids)], fs, fc, delay[ir])
                dt = tau[:, :, ir] - tau[BASE, :, ir].T[None]
                rot = np.exp(2j * np.pi * freq[None, :, None, None] * dt[:, None])

                def scores(y):
                    v = y[None] * rot
                    return np.stack(
                        [
                            [
                                grams(v, sr[ir], st[ids], j, l, plane, ir, ids)
                                for l in LAGS
                            ]
                            for j in CENTERS
                        ]
                    )

                native.append(scores(z))
                # Matched phase-screen control. A random lateral angular
                # spectrum is sampled at the sum of direction sines.
                q = st[ids, None] + sr[None, ir]
                u = rng.normal(size=(3, 24)) + 1j * rng.normal(size=(3, 24))
                waves = np.exp(2j * np.pi * np.linspace(-2, 2, 24)[:, None, None] * q)
                field = (u @ waves.reshape(24, -1)).reshape(z.shape) / np.sqrt(24)
                noise = 0.08 * (
                    rng.normal(size=z.shape) + 1j * rng.normal(size=z.shape)
                )
                control.append(
                    [
                        scores(
                            field * rot[int(np.where(GRID == c)[0][0])].conj() + noise
                        )
                        for c in (1440, 1540, 1620)
                    ]
                )
    return np.stack(native), np.stack(control, 1), ref


def residual(g, w):
    return (
        g[..., 0, 0].real
        + np.einsum("...i,...ij,...j->...", w.conj(), g[..., 1:, 1:], w).real
        - 2 * (w.conj() * g[..., 1:, 0]).sum(-1).real
    ).clip(0)


def fit(g):
    # Train once on OTHER files at 1540, independently by target, lag, band.
    a = g[:, :, BASE]
    w = np.linalg.solve(a[..., 1:, 1:] + 1e-4 * np.eye(2), a[..., 1:, 0, None])[..., 0]
    return w, residual(a, w).clip(1e-5)


def curve(data, w, var):
    err = residual(data, w[:, :, None])
    return (np.log(var[:, :, None]) + err / var[:, :, None]).mean(-1), err.sum(
        -1
    ) / data[..., 0, 0].real.sum(-1).clip(1e-16)


def evaluate(data, train):
    w, var = fit(train)
    loss, nmse = curve(data, w, var)
    out = {}
    for tag, li in [("Near", [0]), ("Far", [1]), ("Both", [0, 1])]:
        search = loss[:, 0, li].mean(1)
        test = nmse[:, 1, li].mean(1)
        best = search.argmin(-1)
        pooled = search.mean(0).argmin()
        out[tag] = dict(
            speed=GRID[best].tolist(),
            pooled=float(GRID[pooled]),
            nll=search.mean(0).tolist(),
            baseline=float(test[:, BASE].mean()),
            local_test=float(test[np.arange(len(test)), best].mean()),
            pooled_test=float(test[:, pooled].mean()),
            gain=float((search[:, BASE] - search.min(1)).mean()),
            boundary=float(np.mean((best == 0) | (best == len(GRID) - 1))),
        )
    return out


def run():
    from native_focus import UNC, EXTERNAL

    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    out = dict(grid=GRID.tolist(), files={}, groups={})
    for name, keys in groups.items():
        data = {}
        for k in keys:
            data[k] = collect(k)
            print(k, flush=True)
        for k in keys:
            others = [data[t] for t in keys if k != t]
            native, controls, ref = data[k]
            train = np.mean([v[0].mean(0) for v in others], 0)
            ctr = np.mean([v[1][1].mean(0) for v in others], 0)
            out["files"][k] = dict(
                ref=ref,
                native=evaluate(native, train),
                control=[evaluate(g, ctr)["Both"] for g in controls],
            )
        out["groups"][name] = keys
    save(out)


def save(out):
    (OUT / "angular_speed.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    names = ["Near", "Far", "Both"]
    rows = list(out["files"].values())
    colors = ["#355977", "#c67a38", "#008375"]
    for i, c in enumerate([1440, 1540, 1620]):
        y = np.mean([r["control"][i]["nll"] for r in rows], 0)
        ax[0].plot(GRID, y - y.min(), color=colors[i], label=str(c))
        ax[0].axvline(c, color=colors[i], ls=":", lw=0.8)
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set(xlabel="Trial speed (m/s)", ylabel="Excess mean score")
    unc = [out["files"][k] for k in out["groups"]["UNC"]]
    ref = np.array([r["ref"] for r in unc])
    ax[1].plot([1380, 1660], [1380, 1660], color="gray", ls="--")
    ax[1].scatter(
        ref.ravel(),
        np.ravel([r["native"]["Both"]["speed"] for r in unc]),
        alpha=0.35,
        s=10,
        color=colors[0],
        label="Tile",
    )
    ax[1].scatter(
        ref.mean(1),
        [r["native"]["Both"]["pooled"] for r in unc],
        marker="x",
        color=colors[1],
        label="File",
    )
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set(xlabel="Reference path speed (m/s)", ylabel="Estimated speed (m/s)")
    for j, (tag, label) in enumerate(
        zip(["baseline", "local_test", "pooled_test"], ["1540", "Tile", "File"])
    ):
        a = [
            np.mean([out["files"][k]["native"]["Both"][tag] for k in keys])
            for keys in out["groups"].values()
        ]
        ax[2].bar(np.arange(3) + 0.24 * (j - 1), a, 0.23, color=colors[j], label=label)
    ax[2].set(
        xticks=range(3), xticklabels=list(out["groups"]), ylabel="Prediction NMSE"
    )
    ax[2].legend(
        frameon=False,
        fontsize=8,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
    )
    for a, t in zip(
        ax, ["A   Matched controls", "B   UNC simulations", "C   Second emission"]
    ):
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(t, loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "angular_speed.png", dpi=165)


if __name__ == "__main__":
    run()
