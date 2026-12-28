"""Measure angular transfer on a common receive aperture, with file-level holdout."""

import json
import numpy as np
import matplotlib.pyplot as plt
from pulse_field import OUT

LAGS = [1, 2, 3, 4, 6, 8]
C = 1540.0


def direction(points, p, n):
    d = p - points
    return (d @ np.array([n[1], -n[0]])) / np.linalg.norm(d, axis=1)


def interpolate(q, x, values):
    # Interpolate focused complex fields, never wrapped phase.
    ix = x.argsort()
    x = x[ix]
    j = np.searchsorted(x, q).clip(1, len(x) - 1)
    w = (q - x[j - 1]) / (x[j] - x[j - 1])
    return values[..., ix[j - 1]] * (1 - w) + values[..., ix[j]] * w


def focused(raw, fs, fc, delay):
    # Extract the same nominal 4 us bands as speckle_rf.crop without
    # materializing a duplicate full RF record for every receive channel.
    length = 2 * round(2e-6 * fs) + 1
    t0 = np.rint(delay * fs).astype(int) - length // 2
    q = t0[..., None] + np.arange(length)
    assert q.min() >= 0 and q.max() < raw.shape[-1]
    win = np.take_along_axis(raw, q, -1) * np.hanning(length)
    f = np.fft.rfftfreq(length, 1 / fs)
    idx = [np.argmin(abs(f - fc * a)) for a in [0.8, 1, 1.2]]
    return (
        np.fft.rfft(win, axis=-1)[..., idx]
        * np.exp(2j * np.pi * (delay - t0 / fs)[..., None] * f[idx])
    ).transpose(2, 1, 0)


def sample_file(key):
    from native_focus import DIR, UNC, Cache, h5py, RADIUS, DEPTH

    rows = {lag: [] for lag in LAGS}
    curved = key in UNC
    plane = key.startswith("W")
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
            assert np.allclose(
                np.sort(np.rad2deg(angles)), np.arange(-15, 16), atol=0.01
            )
        for depth in DEPTH:
            for a in (
                np.linspace(-0.19, 0.19, 6) if curved else np.linspace(-0.008, 0.008, 6)
            ):
                n = np.array([np.sin(a), np.cos(a)]) if curved else np.array([0.0, 1.0])
                center = n * RADIUS - [0, RADIUS] if curved else np.array([a, 0])
                point = center + depth * n
                sr = direction(rx, point, n)
                st = np.sin(angles) if plane else direction(tx, point, n)
                mid = np.argmin(abs(st))
                order = np.argsort(st)
                pos = int(np.where(order == mid)[0][0])
                ids = order[pos - 10 : pos + 11]
                assert len(ids) == 21
                # Receiver range for interpolation. Restrict to channels whose gates fit.
                if plane:
                    send = (
                        point[0] * np.sin(angles)
                        + point[1] * np.cos(angles)
                        - np.min(rx[:, 0, None] * np.sin(angles), axis=0)
                    ) / C
                else:
                    send = np.linalg.norm(tx - point, axis=-1) / C
                delay = (
                    np.linalg.norm(rx - point, axis=1)[:, None] / C
                    + (send - init)[None, ids]
                )
                ir = np.where(
                    (abs(sr) < 0.8)
                    & (delay.min(1) > 2.1e-6)
                    & (delay.max(1) < raw.shape[-1] / fs - 2.1e-6)
                )[0]
                z = focused(raw[np.ix_(ir, ids)], fs, fc, delay[ir])
                srx = sr[ir]
                for lag in LAGS:
                    pieces = []
                    for j in [8, 10, 12]:
                        src = [j - lag, j + lag]
                        delta = st[ids[j]] - st[ids[src]]
                        good = abs(srx) < 0.32
                        if not plane:
                            # No target receiver can be a source Tx (reciprocal copy).
                            good &= ~np.isin(ir, ids[src + [j]])
                        good &= (srx > srx.min() + abs(delta).max()) & (
                            srx < srx.max() - abs(delta).max()
                        )
                        if not good.any():
                            continue
                        target = z[:, j, good]
                        arrays = [target]
                        for sign in [0, 1, -1]:
                            arrays.extend(
                                [
                                    interpolate(srx[good] + sign * d, srx, z[:, src[k]])
                                    for k, d in enumerate(delta)
                                ]
                            )
                        pieces.append(
                            (
                                np.stack(arrays, -1),
                                abs(np.arcsin(st[ids[j]]) - np.arcsin(st[ids[src]]))
                                * 180
                                / np.pi,
                            )
                        )
                    assert pieces
                    mat = np.concatenate([p[0] for p in pieces], axis=1)
                    # Tile-level Gram matrices. Divide by observed target power
                    # for scoring and training-file NMSE only.
                    gram = mat.conj().transpose(0, 2, 1) @ mat
                    denom = gram[:, 0, 0].real.sum()
                    gram /= denom
                    assert len(pieces) == 3
                    split = np.stack(
                        [m.conj().transpose(0, 2, 1) @ m / denom for m, _ in pieces]
                    )
                    np.testing.assert_allclose(split.sum(0), gram, atol=1e-10)
                    rows[lag].append(
                        (
                            gram,
                            np.mean([p[1] for p in pieces]),
                            mat.shape[1],
                            depth,
                            split,
                        )
                    )
    return rows


def fit(train, cols):
    G = train[:, cols][:, :, cols]
    rhs = train[:, cols, 0]
    return np.linalg.solve(G + 1e-5 * np.eye(len(cols)), rhs[..., None])[..., 0]


def evaluate(test, w, cols):
    g = test[:, cols][:, :, cols]
    p = float(np.einsum("fi,fij,fj->", w.conj(), g, w).real)
    cross = float(np.sum(w.conj() * test[:, cols, 0]).real)
    return dict(nmse=1 + p - 2 * cross, power=p, overlap=cross / np.sqrt(max(p, 1e-30)))


def fold(rows, key, lag):
    sample = rows[key][lag]
    test = np.mean([v[0] for v in sample], 0)
    train = np.mean([v[0] for k, r in rows.items() if k != key for v in r[lag]], 0)
    methods = {"Same": [1, 2], "Shift": [3, 4], "Opposite": [5, 6], "Single": [3]}
    stats = {}
    for name, cols in methods.items():
        w = fit(train, cols)
        stats[name] = evaluate(test, w, cols)
        # Magnitude of pooled normalized complex overlap, averaged across both sides and bands.
        stats[name]["coherence"] = float(
            np.mean(
                [
                    abs(test[:, 0, i])
                    / np.sqrt(test[:, 0, 0].real * test[:, i, i].real)
                    for i in cols
                ]
            )
        )
    # Fit separately by target direction while retaining the same tile normalization.
    directional = {}
    per_target = {}

    def one_direction(v, j):
        a = v[4][j]
        return a / a[:, 0, 0].real.sum()

    for name in ["Same", "Shift"]:
        cols = methods[name]
        costs = []
        powers = []
        isolated = []
        for j in range(3):
            a = np.mean(
                [v[4][j] for k, r in rows.items() if k != key for v in r[lag]], 0
            )
            b = np.mean([v[4][j] for v in sample], 0)
            score = evaluate(b, fit(a, cols), cols)
            costs.append(float(score["nmse"] - 1 + b[:, 0, 0].real.sum()))
            powers.append(score["power"])
            # Repeat with only one target direction in the entire fold.
            ai = np.mean(
                [
                    one_direction(v, j)
                    for k, r in rows.items()
                    if k != key
                    for v in r[lag]
                ],
                0,
            )
            bi = np.mean([one_direction(v, j) for v in sample], 0)
            isolated.append(evaluate(bi, fit(ai, cols), cols))
        directional[name] = sum(costs)
        per_target[name] = dict(power=sum(powers), isolated=isolated)
    return dict(
        by_target_nmse=directional,
        by_target_details=per_target,
        deg=float(np.mean([v[1] for v in sample])),
        by_depth_deg=[
            float(np.mean([v[1] for v in sample if v[3] == z]))
            for z in sorted(set(v[3] for v in sample))
        ],
        pairs=sum(v[2] for v in sample),
        metrics=stats,
    )


def run():
    from native_focus import UNC, EXTERNAL

    groups = {
        "UNC": UNC,
        "Stanford": [k for k in EXTERNAL if k.startswith("S")],
        "Waterloo": [k for k in EXTERNAL if k.startswith("W")],
    }
    out = dict(files={}, groups={})
    for g, keys in groups.items():
        rows = {}
        for k in keys:
            rows[k] = sample_file(k)
            print(k, flush=True)
        for k in keys:
            out["files"][k] = [fold(rows, k, l) for l in LAGS]
        block = []
        for i, lag in enumerate(LAGS):
            vals = [out["files"][k][i] for k in keys]
            stats = {
                m: {
                    v: float(np.mean([a["metrics"][m][v] for a in vals]))
                    for v in vals[0]["metrics"][m]
                }
                for m in vals[0]["metrics"]
            }
            by_target = {
                tag: float(np.mean([v["by_target_nmse"][tag] for v in vals]))
                for tag in ["Same", "Shift"]
            }
            block.append(
                dict(
                    lag=lag,
                    deg=float(np.mean([v["deg"] for v in vals])),
                    metrics=stats,
                    by_target_nmse=by_target,
                )
            )
        out["groups"][g] = block
    (OUT / "angular_memory.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(
        2, 3, figsize=(11.6, 5.3), layout="constrained", sharex="col"
    )
    for j, (g, rows) in enumerate(out["groups"].items()):
        x = [r["deg"] for r in rows]
        for tag, c in zip(
            ["Same", "Shift", "Opposite", "Single"],
            ["#355977", "#008375", "#c37639", "#926baa"],
        ):
            for i, metric in enumerate(["coherence", "nmse"]):
                if i == 0 and tag == "Single":
                    continue
                a = ax[i, j]
                a.plot(
                    x,
                    [r["metrics"][tag][metric] for r in rows],
                    "o-",
                    label=tag,
                    color=c,
                    ms=4,
                )
                a.spines[["top", "right"]].set_visible(False)
        ax[1, j].plot(
            x,
            [r["by_target_nmse"]["Shift"] for r in rows],
            ":s",
            color="#ce5078",
            ms=3,
            label="Shift per target",
        )
        ax[0, j].set_title(g, weight="bold", loc="left")
        ax[1, j].axhline(1, lw=0.8, color="k")
        ax[1, j].set_xlabel("Mean angular separation (deg)")
        ax[0, j].set_ylim(0, 1)
    ax[0, 0].set_ylabel("Complex coherence")
    ax[1, 0].set_ylabel("Held-out NMSE")
    fig.legend(
        *ax[1, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(OUT / "angular_memory.png", dpi=165)


if __name__ == "__main__":
    run()
