"""Masked RF prediction on Open-H-RF. Only support transmitters for FSA."""

import numpy as np
import sys
from native_focus import (
    h5py,
    DIR,
    UNC,
    EXTERNAL,
    Cache,
    DEPTH,
    RADIUS,
    truth,
    butter,
    sosfiltfilt,
)
from channel_math import masks, loss_table, wave_errors, regression_stats


def run(key, only_reg=False):
    curved = key in UNC
    with h5py.File(DIR / (key + ".h5") if curved else Cache(key)) as f:
        t = f["tracks/track_2" if key.startswith("S") else "tracks/track_0"]
        scan = t["scan"]
        fs = float(scan["sampling_frequency"][()])
        rx = f["probe/probe_geometry"][:, [0, 2]].astype(float)
        tx = scan["transmit_origins"][:, [0, 2]].astype(float)
        initial = scan["initial_times"][:].astype(float)
        raw = t["data/raw_data"][0, :, :, :, 0].astype("f").transpose(0, 2, 1)
        if key.startswith("W"):
            angles = scan["polar_angles"][:]
            ii = np.argsort(abs(angles))[:5]
            filt = butter(4, [2e6, 10e6], btype="bandpass", fs=fs, output="sos")
            for i in ii:
                raw[i] = sosfiltfilt(filt, raw[i], axis=-1)
        curves = []
        waves = []
        regs = []
        for depth in DEPTH:
            for a in (
                np.linspace(-0.19, 0.19, 6) if curved else np.linspace(-0.008, 0.008, 6)
            ):
                direction = (
                    np.array([np.sin(a), np.cos(a)]) if curved else np.array([0.0, 1.0])
                )
                center = (
                    direction * RADIUS - [0, RADIUS] if curved else np.array([a, 0])
                )
                point = center + depth * direction
                if key.startswith("W"):
                    sn = np.sin(angles[ii])
                    send = (
                        point[0] * sn
                        + point[1] * np.cos(angles[ii])
                        - np.min(rx[:, 0, None] * sn, axis=0)
                    ) / 1540 - initial[ii]
                else:
                    assert len(tx) == len(rx)
                    ix = masks(len(tx))[0]
                    ii = ix[np.argsort(np.linalg.norm(tx[ix] - center, axis=1))[:5]]
                    send = np.linalg.norm(tx[ii] - point, axis=1) / 1540 - initial[ii]
                pts = np.broadcast_to(point, (len(ii), 2))
                regs.append(
                    [
                        regression_stats(raw[ii], rx, center, pts, depth, send, fs, j)
                        for j in range(2)
                    ]
                )
                if only_reg:
                    continue
                waves.append(
                    [
                        wave_errors(raw[ii], rx, center, pts, depth, send, fs, angle)
                        for angle in (15, 30, 45)
                    ]
                )

                curves.append(
                    [
                        loss_table(raw[ii], rx, center, pts, depth, send, fs, j)
                        for j in range(2)
                    ]
                )
        np.save(DIR / (key + "reg.npy"), np.array(regs))
        if only_reg:
            return
        result = np.array(curves)
        np.savez(
            DIR / (key + "masked.npz"),
            curves=result,
            waves=np.array(waves),
            ref=truth(t) if curved else np.nan,
        )
        print(key, result.mean(0)[:, [0, 33]], flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:] or UNC + list(EXTERNAL):
        run(key)
