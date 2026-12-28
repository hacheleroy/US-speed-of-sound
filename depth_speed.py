"""Where does shallow prediction come from? Fixed-geometry phase perturbations."""

import json
import numpy as np
import matplotlib.pyplot as plt
from local_spectrum import tile, weights, TRAIN, TEST, OUT
from angular_speed import delays, GRID, BASE, C

OFFSETS = [-40, 0, 40]


def screen(t):
    # Rephase a fixed RF window along a constant central echo-time path.
    tau = delays(
        t["rx"],
        t["tx"],
        t["center"],
        t["normal"],
        t["depth"],
        GRID,
        t["ang"] if len(t["ang"]) else None,
    ).transpose(0, 2, 1)
    return np.exp(
        2j * np.pi * t["freq"][None, :, None, None] * (tau - tau[BASE])[:, None]
    ).reshape(len(GRID), -1)


def predictor(z, w, level):
    # Each band is fitted alone. Keep the previous inner-fold loading fixed.
    K = (z.T * w) @ z.conj() * np.kron(np.eye(3), np.ones((32, 32)))
    if level is None:
        return np.zeros((48, 48), dtype=complex)
    return (
        np.linalg.solve(
            K[np.ix_(TRAIN, TRAIN)] + level * np.eye(48), K[np.ix_(TRAIN, TEST)]
        )
        .conj()
        .T
    )


def residual(pred, target):
    return np.sum(abs(pred - target) ** 2, axis=-1) / np.sum(abs(target) ** 2, axis=-1)


def split(W, z):
    # The output and input flatten as frequency, receive index, emission index.
    same = TEST[:, None] // 4 == TRAIN[None, :] // 4
    a = (W * same) @ z[TRAIN]
    b = (W * (~same)) @ z[TRAIN]
    y = z[TEST]
    # Random per-channel phases common to all Tx and frequencies. Exact mean
    # squared residual after destroying coherence between distinct receivers.
    pieces = (W * z[TRAIN][None, :]).reshape(48, 3, 8, 2).sum((1, 3))
    pieces[np.arange(48), TEST // 4 % 8] = 0
    return dict(
        full=float(residual(a + b, y)),
        same=float(residual(a, y)),
        other=float(residual(b, y)),
        scrambled=float(
            residual(a, y) + (abs(pieces) ** 2).sum() / (abs(y) ** 2).sum()
        ),
        same_power=float((abs(a) ** 2).sum() / (abs(y) ** 2).sum()),
        other_power=float((abs(b) ** 2).sum() / (abs(y) ** 2).sum()),
    )


def curves(W, z, phase):
    rows = []
    for off in OFFSETS:
        y = z[None, :] * phase * phase[BASE + off // 5].conj()
        pred = (y[:, TRAIN] @ W.T).reshape(len(GRID), 24, 2)
        ref = y[:, TEST].reshape(len(GRID), 24, 2)
        rows.append(np.stack([residual(pred[:, :, k], ref[:, :, k]) for k in range(2)]))
    return np.stack(rows)


def scan(loss):
    # loss [injection, target, candidate]. Fit target A, evaluate target B.
    j = loss[:, 0].argmin(-1)
    best = GRID[j]
    return dict(
        speed=best.tolist(),
        shift=(best - best[1]).tolist(),
        nominal=float(loss[1, 1, BASE]),
        transfer=float(loss[1, 1, j[1]]),
        span=float(np.ptp(loss[1, 0])),
        boundary=bool(j[1] in (0, len(GRID) - 1)),
    )


def angular_check(key):
    # Independent of the learned weights. Use all 31 native emissions.
    from native_focus import Cache, h5py
    from speckle_rf import crop, select, masks

    with h5py.File(Cache(key)) as f:
        t = f["tracks/track_0"]
        s = t["scan"]
        fs, fc = [float(s[q][()]) for q in ["sampling_frequency", "center_frequency"]]
        rx = f["probe/probe_geometry"][:, [0, 2]].astype(float)
        support = masks(len(rx))[0]
        angles = s["polar_angles"][:].astype(float)
        ids = angles.argsort()
        a = angles[ids]
        assert np.allclose(np.rad2deg(a), np.arange(-15, 16))
        bias = (
            -s["initial_times"][:].astype(float)[ids]
            - np.min(rx[:, 0, None] * np.sin(a), axis=0) / C
        )
        raw = t["data/raw_data"][0, :, :, :, 0].transpose(2, 0, 1)
        result = []
        for d in [0.012, 0.020, 0.028, 0.036]:
            values = []
            for x in np.linspace(-0.008, 0.008, 6):
                ir = select(support, rx, np.array([x, 0]), d, 8)
                tau = (
                    np.linalg.norm(rx[ir] - [x, d], axis=1)[:, None] / C
                    + (x * np.sin(a) + d * np.cos(a)) / C
                    + bias
                )
                freq, y = crop(raw[ir[:, None], ids], fs, fc, tau)
                z = y.reshape(3, 8, 31) * np.exp(2j * np.pi * freq[:, None, None] * tau)
                z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1.0e-12)
                row = {}
                for lag in [1, 2, 4, 8]:
                    corr = (z[:, :, lag:] * z[:, :, :-lag].conj()).sum(1)
                    row[str(lag)] = [float(corr.real.mean()), float(abs(corr).mean())]
                values.append(row)
            result.append(values)
        return result


def experiment():
    from speckle_rf import DIR

    prev = json.loads((OUT / "local_spectrum.json").read_text())
    output = {}
    for name, records in prev["files"].items():
        data = {}
        for k in records:
            with np.load(DIR / (k + "field.npz")) as source:
                a = {
                    s: source[s][:, 0]
                    for s in [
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
                ref = source["ref"].ravel()
            data[k] = []
            for j in range(24):
                t = {s: v[j] for s, v in a.items()}
                speed = ref[j if len(ref) > 1 else 0]
                data[k].append(
                    dict(
                        **tile(t),
                        phase=screen(t),
                        ref=float(speed) if np.isfinite(speed) else None
                    )
                )
        files = {}
        for k, r in records.items():
            level = prev["ridge"][r["indices"]["Separate"]]
            pool = [u for l, tiles in data.items() if l != k for u in tiles]
            features = np.stack([u["feature"] for u in pool])
            z = np.stack([u["z"] for u in pool])
            rows = []
            for j, t in enumerate(data[k]):
                w = weights(features, t["feature"])
                W = predictor(z, w, level)
                parts = split(W, t["z"])
                assert np.isclose(parts["full"], r["selected"]["Separate"][j])
                loss = curves(W, t["z"], t["phase"])
                same = TEST[:, None] // 4 == TRAIN[None, :] // 4
                separate = curves(W * same, t["z"], t["phase"])
                rows.append(dict(**parts, ref=t["ref"], loss=loss, restricted=separate))
            bydepth = []
            for d in range(4):
                block = rows[d * 6 : (d + 1) * 6]
                loss = np.mean([v["loss"] for v in block], axis=0)
                restricted = np.mean([v.pop("restricted") for v in block], axis=0)
                bydepth.append(
                    dict(**scan(loss), same_rx=scan(restricted), curves=loss.tolist())
                )
            for u in rows:
                u.update(scan(u.pop("loss")))
            files[k] = dict(rows=rows, depth=bydepth, level=level)
            if name == "Waterloo":
                files[k]["angular"] = angular_check(k)
        output[name] = files
    save(output)


def save(output):
    summary = {}
    fig, ax = plt.subplots(1, 3, figsize=(11.9, 3.8), layout="constrained")
    depths = [12, 20, 28, 36]
    for name, files in output.items():
        stats = []
        for d in range(4):
            rows = [r for f in files.values() for r in f["rows"][6 * d : 6 * d + 6]]
            blocks = [f["depth"][d] for f in files.values()]
            err = np.array([r["shift"] for r in blocks])[:, [0, 2]] - np.array(
                [-40, 40]
            )
            stats.append(
                dict(
                    **{
                        k: float(np.mean([r[k] for r in rows]))
                        for k in [
                            "same",
                            "other",
                            "scrambled",
                            "full",
                            "same_power",
                            "other_power",
                        ]
                    },
                    **{
                        k: float(np.mean([r[k] for r in blocks]))
                        for k in ["nominal", "transfer", "span", "boundary"]
                    },
                    shift_rmse=float(np.sqrt((err**2).mean()))
                )
            )
        summary[name] = stats
        print(
            name,
            [
                (
                    round(s["full"], 5),
                    round(s["same"], 5),
                    round(s["other"], 5),
                    round(s["shift_rmse"], 2),
                )
                for s in stats
            ],
        )
    for key, c, m, label in zip(
        ["full", "same", "other", "scrambled"],
        ["#007868", "#b47427", "#344b66", "#915789"],
        ["o", "^", "s", "+"],
        ["Full", "Same Rx", "Other Rx", "Random phase"],
    ):
        ax[0].plot(
            depths,
            [r[key] for r in summary["Waterloo"]],
            label=label,
            color=c,
            marker=m,
        )
    for k, color in zip(output["Waterloo"], ["#007868", "#b47427", "#344b66"]):
        d = output["Waterloo"][k]["depth"][0]
        ax[1].plot(GRID, d["curves"][1][0], label=k, color=color)
        ax[2].plot(OFFSETS, d["shift"], marker="o", color=color, label=k)
    ax[0].axhline(1, ls="--", color="grey")
    ax[0].set(xticks=depths, xlabel="Depth (mm)", ylabel="Prediction NMSE")
    ax[1].axvline(C, ls="--", color="grey")
    ax[1].set(xlabel="Candidate speed (m/s)", ylabel="First target NMSE")
    same_curves = np.array(
        [v["depth"][0]["same_rx"]["shift"] for v in output["Waterloo"].values()]
    )
    ax[2].plot(
        OFFSETS, same_curves.mean(0), ":", marker="s", color="#874878", label="Same Rx"
    )
    ax[2].plot(OFFSETS, OFFSETS, "--", color="grey", label="Ideal")
    ax[2].set(
        xticks=OFFSETS, xlabel="Injected shift (m/s)", ylabel="Estimated shift (m/s)"
    )
    for a, title in zip(
        ax,
        ["A   Waterloo calf", "B   Native data at 12 mm", "C   Perturbation at 12 mm"],
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "depth_speed.png", dpi=165)
    for v in output.values():
        for record in v.values():
            for r in record["depth"]:
                r["curves"] = np.round(r["curves"], 8).tolist()
    (OUT / "depth_speed.json").write_text(
        json.dumps(
            dict(grid=GRID.tolist(), offsets=OFFSETS, summary=summary, files=output),
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    experiment()
