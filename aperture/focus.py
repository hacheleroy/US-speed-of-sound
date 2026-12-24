"""P0. A band of the focused reflection matrix, saved per firing for later masks."""

import ctypes as ct, sys, subprocess, tempfile, hashlib, time
from pathlib import Path
import numpy as np
from .data import complete, ROWS, load, data
from nvraw.focus import E, X, Z, FS, FC

OFF = np.arange(-2, 3) * 0.30


def times():
    x, z = np.meshgrid(X, Z)
    # First row represents the surface. Small half-offsets extend past the lateral grid.
    return np.ascontiguousarray(
        np.hypot(
            x.ravel()[:, None, None] + OFF[None, :, None] / 2 - E,
            z.clip(0.1).ravel()[:, None, None],
        )
        / 1.54,
        dtype="f",
    )


def compile_kernel(tmp):
    so = Path(tmp) / "focus.so"
    subprocess.run(
        [
            "g++",
            "-fPIC",
            "-shared",
            "-fopenmp",
            "-O3",
            "-march=native",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(so),
        ],
        check=True,
    )
    op = ct.CDLL(str(so)).focus
    arr = lambda dt: np.ctypeslib.ndpointer(dt, flags="C_CONTIGUOUS")
    op.argtypes = [
        ct.c_int,
        arr("complex64"),
        ct.c_float,
        arr("float32"),
        arr("complex64"),
    ]
    op.restype = None
    return op


def direct(iq, t0, t):
    out = []
    j = np.arange(180)[None, :]
    for ti, tr in zip(t, t[::-1]):
        tau = ti[:, None] + tr
        a = (tau - t0) * FS
        k = np.floor(a).astype("i").clip(0, 1022)
        i = np.arange(180)[:, None]
        v = iq[i, k, j] + (a - k) * (iq[i, k + 1, j] - iq[i, k, j])
        out.append(
            np.mean(v * np.exp(2j * np.pi * FC * tau) * ((a >= 0) & (a < 1023)), 1)
        )
    return np.array(out)


def run(folder, wait=False):
    complete()
    T = times()
    with tempfile.TemporaryDirectory() as tmp:
        op = compile_kernel(tmp)
        for key in ROWS:
            path = folder / f"r-{key}.npz"
            if path.exists():
                continue
            start = time.monotonic()
            while (
                wait
                and not (folder / f"{key}.ok").exists()
                and time.monotonic() - start < 600
            ):
                time.sleep(2)
            data.validate(folder / f"{key}.h5", key)
            iq, c, t0 = load(folder, key, True)
            r = np.empty((1024, 5, 180), "complex64")
            op(len(T), iq, t0, T, r)
            idx = [75, 380, 774, 1010]
            ref = np.stack([direct(iq, t0, T[p]) for p in idx])
            err = np.linalg.norm(ref - r[idx]) / np.linalg.norm(ref)
            assert err < 0.001 and np.isfinite(r).all(), err
            R = r.mean(-1)
            rec = np.linalg.norm(R - R[:, ::-1]) / np.linalg.norm(R)
            np.savez(path, r=r.reshape(32, 32, 5, 180), y=c, check=err, rec=rec)
            print(key, err, rec)
            del iq
    from .study import audit

    audit(folder)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--wait" in sys.argv)
