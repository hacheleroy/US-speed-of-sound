"""Full-aperture checks and dynamic-aperture DAS on five pilot simulations."""

from pathlib import Path
import ctypes as ct
import json
import subprocess
import sys
import tempfile
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
from .data import OUT, ROWS, TX, validate

E = np.linspace(-17.9895, 17.9895, 180)
X = np.linspace(E[0], E[-1], 32)
Z = np.linspace(-0.28875, 40.656, 32)
FS, FC = 13.33, 6.5


def load(folder, key, full=False):
    import h5py, hdf5plugin

    path = folder / f"{key}.h5"
    assert path.with_suffix(".ok").exists()
    if full and ROWS[str(key)]["split"] != "pilot":
        raise ValueError("Only pilots have full aperture files")
    with h5py.File(path) as f:
        tr = f["tracks/track_0"]
        scan = tr["scan"]
        times = scan["initial_times"][()] * 1e6
        np.testing.assert_allclose(times, times[0])
        for k, v in [
            ("sampling_frequency", FS),
            ("center_frequency", FC),
            ("demodulation_frequency", FC),
        ]:
            assert np.isclose(scan[k][()] * 1e-6, v)
        np.testing.assert_allclose(f["probe/probe_geometry"][:, 0] * 1000, E, atol=1.0e-5)
        a = tr["data/sos_map/coordinates"][()] * 1000
        np.testing.assert_allclose(a[0, :, 0], X, atol=1.0e-5)
        np.testing.assert_allclose(a[:, 0, 2], Z, atol=1.0e-5)
        c = tr["data/sos_map/values"][0]
        raw = tr["data/raw_data"]
        iq = raw[0] if full else np.concatenate([raw[0, i : i + 10] for i in TX[::10]])
        iq = iq.view("complex64").squeeze(-1)
        assert np.isfinite(iq).all()
        return iq, c, float(times[0])


def travel(x, z, c):
    # Midpoint quadrature with constant extension beyond boundary nodes.
    dist = np.hypot(x[:, None] - E, z[:, None]).astype("f")
    if np.isscalar(c):
        return dist * (1000 / c)
    tt = np.zeros_like(dist)
    for s in (np.arange(32) + 0.5) / 32:
        xx = ((s * x[:, None] + (1 - s) * E - X[0]) / (X[1] - X[0])).astype("f")
        zz = np.broadcast_to(((s * z[:, None] - Z[0]) / (Z[1] - Z[0])).astype("f"), xx.shape)
        tt += map_coordinates(1000 / c, [zz, xx], order=1, mode="nearest")
    return dist * (tt / 32)


def compile_das(tmp):
    path = Path(tmp) / "focus.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-fopenmp",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    fun = ct.CDLL(str(path)).das
    fun.restype = None
    arr = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    fun.argtypes = [
        ct.c_int,
        arr("complex64"),
        arr("float32"),
        arr("int32"),
        ct.c_float,
        ct.c_float,
        ct.c_float,
        arr("float32"),
    ]
    return fun


def image(fun, iq, x, z, c, t0, sign=1):
    assert iq.shape == (180, 1024, 180) and x.shape == z.shape
    grid = x.shape
    x, z = x.ravel(), z.ravel()
    # F number 1.25 in both transmit and receive.
    ap = np.stack([np.searchsorted(E, x - z * 0.4), np.searchsorted(E, x + z * 0.4)], 1).astype("i")
    result = np.empty((x.size, 2), "f")
    t = travel(x, z, c)
    assert t.shape == (x.size, 180)
    fun(len(x), iq, t, ap, FS, FC * sign, t0, result)
    return result.T.reshape((2,) + grid)


def main(folder):
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        fun = compile_das(tmp)
        x, z = np.meshgrid(np.linspace(-17, 17, 192), np.linspace(4, 39, 200))
        for key in range(5):
            validate(folder / f"{key}.h5", str(key))
            iq, c, t0 = load(folder, key, True)
            err = np.linalg.norm(iq - iq.transpose(2, 1, 0)) / np.linalg.norm(iq)
            a, u = image(fun, iq, x, z, 1540.0, t0)
            b, v = image(fun, iq, x, z, c, t0)
            row = dict(
                pilot=key,
                t0_us=t0,
                reciprocity=float(err),
                min_c=float(c.min()),
                max_c=float(c.max()),
                mean_c=float(c.mean()),
                fixed_cf=float(u.mean()),
                map_cf=float(v.mean()),
            )
            if key == 0:
                row["conjugated_phase_cf"] = float(
                    image(fun, iq, x[::6, ::6], z[::6, ::6], 1540.0, t0, -1)[1].mean()
                )
                np.savez(folder / "pilot.npz", a=a, b=b, c=c)
            rows.append(row)
            print(row, flush=True)
            del iq
    (OUT / "focus.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    plot(folder, rows)


def plot(folder, rows):
    d = np.load(folder / "pilot.npz")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), layout="constrained")
    scale = np.percentile(np.stack([d["a"], d["b"]]), 99.95)
    for ax, key, title in zip(axes[:2], ["a", "b"], ["Fixed 1540 m/s", "Supplied map"]):
        im = ax.imshow(
            20 * np.log10(np.maximum(d[key] / scale, 1.0e-5)),
            extent=(-17, 17, 39, 4),
            cmap="gray",
            vmin=-45,
            vmax=0,
        )
        ax.set(title=title, xlabel="x (mm)")
    fig.colorbar(im, ax=axes[:2], shrink=0.75, label="dB")
    axes[0].set_ylabel("Depth (mm)")
    im = axes[2].imshow(d["c"], extent=(X[0], X[-1], Z[-1], Z[0]), cmap="viridis")
    axes[2].set(title="Reference", xlabel="x (mm)")
    fig.colorbar(im, ax=axes[2], shrink=0.75, label="m/s")
    for row in rows:
        axes[3].plot([0, 1], [row["fixed_cf"], row["map_cf"]], "-o", color="#087572", alpha=0.75)
    axes[3].set(
        xticks=[0, 1], xticklabels=["Fixed", "Map"], xlim=(-0.2, 1.2), title="Mean coherence factor"
    )
    axes[3].grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "focus.png", dpi=140)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
