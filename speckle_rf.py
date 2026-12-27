"""Replay native RF with identical windows across all candidate speeds."""

from native_focus import DIR, UNC, EXTERNAL, Cache, DEPTH, RADIUS, truth, h5py
from channel_math import masks
from speckle_model import operator, matched, scores, GRID
import numpy as np
import sys


def select(ids, geometry, center, depth, n):
    d = np.linalg.norm(geometry[ids] - center, axis=1)
    a = ids[d < depth * 0.47]
    if len(a) < n:
        a = np.sort(ids[np.argsort(d)[:n]])
    return a[np.rint(np.linspace(0, len(a) - 1, n)).astype(int)]


def crop(raw, fs, fc, delay):
    # FFT phase corrected to a common time origin for each Tx-Rx pair.
    length = 2 * round(2e-6 * fs) + 1
    t0 = np.rint(delay * fs).astype(int) - length // 2
    q = t0[..., None] + np.arange(length)
    assert q.min() >= 0 and q.max() < raw.shape[-1]
    win = np.take_along_axis(raw, q, -1) * np.hanning(length)
    f = np.fft.rfftfreq(length, 1 / fs)
    ii = np.array([np.argmin(abs(f - x * fc)) for x in (0.8, 1.0, 1.2)])
    assert len(set(ii)) == 3
    Y = np.fft.rfft(win, axis=-1)[..., ii] * np.exp(
        -2j * np.pi * (t0[..., None] / fs) * f[ii]
    )
    return f[ii], Y.reshape(-1, 3).T


def run(key, evaluate=None, suffix="speckle", *, validation=False, hold_tx=False):
    if hold_tx and (validation or evaluate is None):
        raise ValueError("Transmission split requires its own evaluator")
    curved = key in UNC
    with h5py.File(DIR / (key + ".h5") if curved else Cache(key)) as f:
        t = f["tracks/track_2" if key.startswith("S") else "tracks/track_0"]
        s = t["scan"]
        fs, fc = [float(s[z][()]) for z in ["sampling_frequency", "center_frequency"]]
        rx = f["probe/probe_geometry"][:, [0, 2]].astype(float)
        tx = s["transmit_origins"][:, [0, 2]].astype(float)
        initial = s["initial_times"][:].astype(float)
        raw = t["data/raw_data"][0, :, :, :, 0].astype("f").transpose(2, 0, 1)
        support, inner, test = masks(len(rx))
        rows = []
        sims = []
        for depth in DEPTH:
            for a in (
                np.linspace(-0.19, 0.19, 6) if curved else np.linspace(-0.008, 0.008, 6)
            ):
                normal = (
                    np.array([np.sin(a), np.cos(a)]) if curved else np.array([0.0, 1.0])
                )
                center = normal * RADIUS - [0, RADIUS] if curved else np.array([a, 0])
                point = center + normal * depth
                ir = np.r_[
                    select(support, rx, center, depth, 8),
                    select(test, rx, center, depth, 4),
                ]
                if hold_tx:
                    # Receive on support only. Disjoint Tx index pools prevent
                    # reciprocal train/test matches for synthetic aperture.
                    ir = ir[:8]
                if validation:
                    ir = np.r_[ir, select(inner, rx, center, depth, 4)]
                angles = None
                if key.startswith("W"):
                    ang = s["polar_angles"][:].astype(float)
                    it = np.argsort(abs(ang))[:4]
                    if hold_tx:
                        it = it[np.argsort(ang[it])][[0, 2, 1, 3]]
                    angles = ang[it]
                    bias = (
                        -initial[it]
                        - np.min(rx[:, 0, None] * np.sin(angles), axis=0) / 1540
                    )
                    send = (
                        point[0] * np.sin(angles) + point[1] * np.cos(angles)
                    ) / 1540
                else:
                    it = select(support, tx, center, depth, 4)
                    if hold_tx:
                        it = np.r_[
                            select(inner, tx, center, depth, 2),
                            select(test, tx, center, depth, 2),
                        ]
                        assert not np.intersect1d(ir, it).size
                    bias = -initial[it]
                    send = np.linalg.norm(tx[it] - point, axis=1) / 1540
                delay = (
                    np.linalg.norm(rx[ir] - point, axis=1)[:, None] / 1540 + send + bias
                )
                freq, y = crop(raw[ir[:, None], it], fs, fc, delay)
                y *= np.exp(2j * np.pi * freq[:, None] * np.tile(bias, len(ir)))
                if evaluate is not None:
                    entries, sim = evaluate(
                        tx[it],
                        rx[ir],
                        center,
                        normal,
                        depth,
                        freq,
                        angles,
                        y,
                        90120 + len(rows) if key == UNC[0] else None,
                    )
                    if sim is not None:
                        sims.append(sim)
                    rows.append(entries)
                    continue
                entries = []
                for width in (0.06, 0.24):
                    A = operator(
                        tx[it],
                        rx[ir],
                        center,
                        normal,
                        depth,
                        freq,
                        width,
                        angles=angles,
                    )
                    entries.append(scores(A, y, 32))
                    if curved and key == UNC[0] and width == 0.06:

                        def make(w, speeds):
                            return operator(
                                tx[it],
                                rx[ir],
                                center,
                                normal,
                                depth,
                                freq,
                                w,
                                speeds,
                                angles,
                            )

                        sims.append(matched(make, 77100 + len(rows)))
                rows.append(entries)
        out = {
            name: np.array([[e[name] for e in row] for row in rows])
            for name in rows[0][0]
        }
        ref = (
            truth(t)
            if curved
            else (
                float(f["custom/through_tx_speed_of_sound"][()])
                if key.startswith("W")
                else (1460.0 if key == "SATS" else np.nan)
            )
        )
        np.savez(DIR / (key + suffix + ".npz"), **out, ref=ref, sims=np.array(sims))
        if evaluate is not None:
            print(
                key, out["nmse"].mean(0) if "nmse" in out else "extracted", flush=True
            )
            return
        print(
            key,
            GRID[out["loglik"].sum(0).argmax(1)],
            out["nmse"].mean(0),
            out["fixed"].mean(0),
            flush=True,
        )


if __name__ == "__main__":
    for key in sys.argv[1:] or UNC + list(EXTERNAL):
        run(key)
