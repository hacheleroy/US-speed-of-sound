"""Estimate apparent speed by receive coherence on native array geometries."""

from native_data import DIR, EXTERNAL, UNC, Cache
from scipy.signal import hilbert, butter, sosfiltfilt
import numpy as np
from pathlib import Path
import h5py, hdf5plugin
import sys

from native_math import SPEED, DEPTH

RADIUS = 0.04957


def pixels(curved):
    # Local radial profiles for UNC. Straight profiles for linear probes.
    u = np.linspace(-0.19, 0.19, 6) if curved else np.linspace(-0.008, 0.008, 6)
    a, d = np.meshgrid(u, DEPTH)
    i, j = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 6))
    a = a.ravel()[:, None] + i.ravel() * (0.023 if curved else 0.0012)
    d = d.ravel()[:, None] + j.ravel() * 0.0018
    if curved:
        x = (d + RADIUS) * np.sin(a)
        z = (d + RADIUS) * np.cos(a) - RADIUS
    else:
        x, z = a, d
    return np.stack((x, z), -1), a, d


def truth(t):
    # Reference starts at 5 mm. Extend the first row only for path averaging.
    co = t["data/sos_map/coordinates"][:]
    v = t["data/sos_map/values"][0]
    depth = np.hypot(co[:, 0, 0], co[:, 0, 2] + RADIUS) - RADIUS
    angle = np.arctan2(co[0, :, 0], co[0, :, 2] + RADIUS)
    ref = []
    for z in DEPTH:
        row = []
        for a in np.linspace(-0.19, 0.19, 6):
            w = np.diff(np.r_[0, (depth[:-1] + depth[1:]) / 2, depth[-1]].clip(0, z))
            row.append(z / np.mean(w @ (1 / v[:, abs(angle - a) < 0.038])))
        ref.append(row)
    return np.array(ref)


def score(rf, fs, initial, tx, rx, pts, depth, angles=None, fold=0, timed=False):
    # Split receive channels, keeping identical transmit data in both halves.
    # Centre of each local aperture follows the physical ray.
    center = pts.mean(0)
    axis = center.copy()
    if angles is None and np.ptp(rx[:, 1]) > 0.001:
        axis[1] += RADIUS
        axis = axis / np.linalg.norm(axis) * RADIUS - [0, RADIUS]
    else:
        axis[1] = 0
    dist = np.linalg.norm(rx - axis, axis=1)
    ir = np.where(dist < depth * 0.46)[0][fold::2]
    if angles is None:
        it = np.where(np.linalg.norm(tx - axis, axis=1) < depth * 0.40)[0][::2]
        send = np.linalg.norm(pts[:, None] - tx[it], axis=2)
    else:
        it = np.argsort(abs(angles))[:5]
        sin = np.sin(angles[it])
        send = pts[:, 0, None] * sin + pts[:, 1, None] * np.sqrt(1 - sin**2)
    receive = np.linalg.norm(pts[:, None] - rx[ir], axis=2)
    length = send[:, :, None] + receive[:, None, :]
    # The programmed plane-wave delay is fixed in seconds.
    bias = -initial[it].astype(float)
    if angles is not None:
        bias -= np.min(rx[:, 0, None] * sin, axis=0) / 1540
    curve = []
    for c in SPEED:
        if timed:
            # Follow the same nominal central echo time as trial speed varies.
            if angles is None and np.ptp(rx[:, 1]) > 0.001:
                a = pts + [0, RADIUS]
                unit = a / np.linalg.norm(a, axis=1, keepdims=True)
                probe = unit * RADIUS - [0, RADIUS]
            else:
                probe = pts.copy()
                probe[:, 1] = 0
            point = probe + (pts - probe) * (c / 1540)
            receive = np.linalg.norm(point[:, None] - rx[ir], axis=2)
            if angles is None:
                send = np.linalg.norm(point[:, None] - tx[it], axis=2)
            else:
                # Preserve the steering slowness programmed at 1540 m/s.
                sn = sin * c / 1540
                send = point[:, 0, None] * sn + point[:, 1, None] * np.sqrt(1 - sn**2)
            length = send[:, :, None] + receive[:, None, :]
        q = (length / c + bias[None, :, None]) * fs
        j = np.floor(q).astype(np.int32)
        assert j.min() >= 0 and j.max() + 1 < rf.shape[1]
        a = rf[it[:, None], j, ir]
        b = rf[it[:, None], j + 1, ir]
        u = a + (q - j) * (b - a)
        if angles is None:
            u = u.sum(1, keepdims=True)
        curve.append(
            np.sum(abs(u.sum(-1)) ** 2) / (len(ir) * np.sum(abs(u) ** 2) + 1e-20)
        )
    return curve


def run(key, mode):
    curved = key in UNC
    with h5py.File(DIR / (key + ".h5") if curved else Cache(key)) as f:
        t = f["tracks/track_2" if key.startswith("S") else "tracks/track_0"]
        s = t["scan"]
        fs = float(s["sampling_frequency"][()])
        tx = s["transmit_origins"][:, [0, 2]].astype(float)
        rx = f["probe/probe_geometry"][:, [0, 2]].astype(float)
        initial = s["initial_times"][:]
        angles = s["polar_angles"][:] if key.startswith("W") else None
        raw = t["data/raw_data"][0, :, :, :, 0].astype("f")
        if key.startswith("W") and mode != "raw":
            filt = butter(4, [2e6, 10e6], btype="bandpass", fs=fs, output="sos")
            for j in range(len(raw)):
                raw[j] = sosfiltfilt(filt, raw[j], axis=0)
        rf = np.empty(raw.shape, np.complex64)
        for i in range(0, len(raw), 8):
            rf[i : i + 8] = hilbert(raw[i : i + 8], axis=1)
        del raw
        points, _, depth = pixels(curved)
        curves = np.array(
            [
                [
                    score(
                        rf,
                        fs,
                        initial,
                        tx,
                        rx,
                        p,
                        d.mean(),
                        angles,
                        fold,
                        mode == "time",
                    )
                    for p, d in zip(points, depth)
                ]
                for fold in [0, 1]
            ]
        )
        ref = (
            truth(t)
            if curved
            else (
                float(f["custom/through_tx_speed_of_sound"][()])
                if angles is not None
                else (1460.0 if key == "SATS" else np.nan)
            )
        )
        print(key, SPEED[curves.mean(1).argmax(-1)], np.mean(ref), flush=True)
        np.savez(DIR / (key + mode + ".npz"), curves=curves, ref=ref)


if __name__ == "__main__":
    for key in sys.argv[1:] or UNC + list(EXTERNAL):
        for mode in (
            ["raw", "band", "time"] if key.startswith("W") else ["raw", "time"]
        ):
            run(key, mode)
