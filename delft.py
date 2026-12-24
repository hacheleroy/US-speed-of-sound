"""Fetch the directory and scan records by HTTP byte range."""

from pathlib import Path
import urllib.request as u
import zipfile
import time, sys
from concurrent.futures import ThreadPoolExecutor

import io
import json
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

URL = "https://surfdrive.surf.nl/index.php/s/UiT80Pb9NH8li0f/download"
SIZE = 3152111315


def read(lo, hi):
    for attempt in range(3):
        try:
            request = u.Request(URL, headers={"Range": f"bytes={lo}-{hi-1}"})
            with u.urlopen(request, timeout=80) as f:
                if f.status != 206 or f.headers["Content-Range"] != f"bytes {lo}-{hi-1}/{SIZE}":
                    raise ValueError(f.headers["Content-Range"])
                buf = f.read(hi - lo)
                if len(buf) != hi - lo:
                    raise ValueError("incomplete response")
                return buf
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def directory(folder):
    archive = folder / "directory.zip"
    if not archive.exists():
        lo = SIZE - 3200000
        data = read(lo, SIZE)
        with archive.open("wb") as f:
            f.seek(lo)
            f.write(data)
    return zipfile.ZipFile(archive)


def fetch(folder, start, end):
    path = folder / f"range-{start}-{end}"
    if path.exists() and path.stat().st_size == end - start:
        return
    buf = read(start, end)
    path.write_bytes(buf)
    print(start, end, "ok", flush=True)


def fill(folder, lo, hi):
    block = 12 * 1024**2
    ranges = [(start, min(start + block, hi)) for start in range(lo, hi, block)]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda p: fetch(folder, *p), ranges))
    with (folder / "directory.zip").open("r+b") as f:
        for i, j in ranges:
            f.seek(i)
            f.write((folder / f"range-{i}-{j}").read_bytes())


OUT = Path("results/delft")


def water(z):
    traces = []
    for i in range(176, 276):
        data = z.read(f"challange/emptyscan_450rec/Data/src_000001/rec_{i:06d}")
        x = np.frombuffer(data, "<u2").astype(float) - 8192.0
        spectrum = np.fft.rfft(x)
        spectrum[1000:] = 0
        traces.append(np.fft.irfft(spectrum[:1001], n=2000) / 200)
    return np.array(traces)


def extract(folder):
    folder.mkdir(exist_ok=True, parents=True)
    directory(folder).close()
    fill(folder, 611886614, 669321051)
    fill(folder, 1612, 611886614)
    # Use the authors' Fourier-downsampled phantom scan. ZIP read checks the CRC.
    with directory(folder) as z:
        mat = loadmat(
            io.BytesIO(z.read("challange/data.mat")),
            variable_names=["SrcPos", "RecPos", "PhiRec", "PhiSrc", "FullScan", "dtNew"],
        )
        empty = water(z)
    assert np.isclose(mat["dtNew"].item(), 5e-7, atol=1e-14)
    rel = (mat["PhiRec"] - mat["PhiSrc"]) % 360
    i, j = np.where(abs(rel - 180) < 40)
    rid = np.rint((rel[i, j] - 0.4) / 0.8).astype(int) - 175
    assert rid.min() == 0 and rid.max() == 99 and len(i) == 4500
    return (
        dict(
            p=mat["SrcPos"][i] * 1000,
            q=mat["RecPos"][i, j] * 1000,
            rec=rid,
            src=i,
            y=mat["FullScan"][i, j, 500:600],
        ),
        empty,
    )


def delays(a, ref):
    a = a - a.mean(1, keepdims=True)
    ref = ref - ref.mean(1, keepdims=True)
    c = np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(ref).conj(), n=a.shape[1])
    y = resample(c, a.shape[1] * 8, axis=1)
    l = np.arange(-16, 17)
    m = np.argmax(y[:, l], axis=1)
    k = l[m]
    row = np.arange(len(y))
    u, v, w = y[row, k - 1], y[row, k], y[row, k + 1]
    shift = 0.5 * (u - w) / (u + w - 2 * v)
    return 62.5 * (k + np.clip(shift, -0.5, 0.5)), v / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1)
    )


def reduce(d, water):
    p, q = d["p"], d["q"]
    dt, c = delays(d["y"], water[d["rec"], 500:600])
    impact = (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / np.linalg.norm(p - q, axis=1)
    corrected = dt.copy()
    for i in np.unique(d["src"]):
        use = d["src"] == i
        a, b = [use & (impact * sign > 40) for sign in (-1, 1)]
        line = np.polyfit(
            [np.median(impact[a]), np.median(impact[b])], [np.median(dt[a]), np.median(dt[b])], 1
        )
        corrected[use] -= np.polyval(line, impact[use])
    return impact, dt, corrected, c


def operator(p, q, n=24, radius=36.0):
    # Midpoint quadrature over the 102 mm interval around closest approach.
    v = (q - p) / np.linalg.norm(q - p, axis=1, keepdims=True)
    foot = p - (p * v).sum(1, keepdims=True) * v
    grid = (np.arange(n) + 0.5) * 2 * radius / n - radius
    xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    valid = np.linalg.norm(xy, axis=1) < radius
    a = np.zeros((len(p), n * n))
    for k in range(0, len(p), 200):
        section = slice(k, k + 200)
        points = foot[section, None] + v[section, None] * np.arange(-50.875, 51, 0.25)[:, None]
        ix = np.floor((points + radius) * n / (2 * radius)).astype(int)
        row, col = np.where(((ix >= 0) & (ix < n)).all(-1))
        np.add.at(a, (row + k, ix[row, col, 0] + n * ix[row, col, 1]), 0.25)
    return a[:, valid], xy[valid], valid


def posterior(a, y, root, noise):
    b = a @ root / noise
    s, v = np.linalg.eigh(b.T @ b)
    var = 1 / (1 + np.maximum(s, 0))
    mean = var * ((y / noise) @ b @ v)
    return root @ v, mean, var


def diffusion(mean, var, rng, draws=256, steps=64):
    # Analytic velocity of the conditioned VP interpolant in prior-whitened
    # eigen-coordinates. Same deterministic update as the synthetic DDIM control.
    z = rng.normal(size=(draws, len(mean)))
    da = np.pi / (2 * steps)
    for k in range(steps):
        c, s = np.cos(k * da), np.sin(k * da)
        vel = c * mean + s * c * (var - 1) / (s * s * var + c * c) * (z - s * mean)
        z = np.cos(da) * z + np.sin(da) * vel
    return z


def main(folder):
    OUT.mkdir(exist_ok=True, parents=True)
    data, empty = extract(folder)
    impact, raw, corrected, corr = reduce(data, empty)
    keep = abs(impact) < 35
    a, xy, valid = operator(data["p"][keep], data["q"][keep])
    y = corrected[keep]
    src = data["src"][keep]
    # One mm times one microsecond/metre is one nanosecond.
    prior = 1.5**2 * np.exp(-cdist(xy, xy, "sqeuclidean") / (2 * 4.5**2))
    root = np.linalg.cholesky(prior + 1e-6 * np.eye(len(xy)))
    test = src % 5 == 0
    pool = np.setdiff1d(np.arange(45), np.unique(src[test]))
    schemes = {"36 views": pool, "12 spread": pool[::3], "12 adjacent": pool[:12], "6 spread": pool[::6]}
    report = dict(
        source=URL,
        test_sources=np.unique(src[test]).tolist(),
        test_count=int(test.sum()),
        median_correlation=np.median(corr[keep]),
        raw_rms_ns=np.mean(raw[keep] ** 2) ** 0.5,
        zero_rmse_ns=np.mean(y[test] ** 2) ** 0.5,
        cases={},
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.65), layout="constrained")
    for name, ids in schemes.items():
        tr = np.isin(src, ids)
        at = a[test]
        noise = 10.0
        transform, mean, var = posterior(a[tr], y[tr], root, noise)
        map_mean = transform @ mean
        sd = np.sqrt((transform**2) @ var)
        pred = at @ map_mean
        draws = diffusion(mean, var, np.random.default_rng(23)) @ transform.T
        simulated = draws @ at.T + np.random.default_rng(24).normal(0, noise, (len(draws), len(at)))
        lo, hi = np.quantile(simulated, [0.05, 0.95], axis=0)
        # Matched synthetic control, under the assumed prior and independent noise.
        rng = np.random.default_rng(25)
        sim = (rng.normal(size=(32, len(xy))) @ root.T) @ a.T + noise * rng.normal(size=(32, len(a)))
        b = a[tr] @ transform
        fit = ((sim[:, tr] @ b) * var / noise**2) @ (at @ transform).T
        pred_sd = np.sqrt(((at @ transform) ** 2) @ var + noise**2)
        err = y[test] - pred
        row = dict(
            sources=ids.tolist(),
            train_rays=int(tr.sum()),
            rmse_ns=np.mean(err**2) ** 0.5,
            control_rmse_ns=np.mean((fit - sim[:, test]) ** 2) ** 0.5,
            control_coverage=np.mean(abs(fit - sim[:, test]) <= 1.644854 * pred_sd),
            coverage90=np.mean(abs(err) <= 1.644854 * pred_sd),
            diffusion_coverage=np.mean((y[test] >= lo) & (y[test] <= hi)),
            diffusion_rmse_ns=np.mean((draws.mean(0) @ at.T - y[test]) ** 2) ** 0.5,
            mean_sd_us_m=sd.mean(),
            per_source_rmse_ns=[
                float(np.mean(err[src[test] == j] ** 2) ** 0.5) for j in np.unique(src[test])
            ],
        )
        report["cases"][name] = row
        print(name, row)
        if name == "36 views":
            for ax, values, title, cmap, bounds in [
                (
                    axes[0],
                    1e6 / (1e6 / 1490 + map_mean) - 1490,
                    "Apparent speed change (m/s)",
                    "RdBu_r",
                    (-5, 5),
                ),
                (axes[1], sd, "Posterior SD (µs/m)", "viridis", (0, 1.5)),
            ]:
                img = np.full(24**2, np.nan)
                img[valid] = values
                im = ax.imshow(
                    img.reshape(24, 24),
                    extent=(-36, 36, -36, 36),
                    origin="lower",
                    cmap=cmap,
                    vmin=bounds[0],
                    vmax=bounds[1],
                )
                ax.set(title=title, xlabel="x (mm)", ylabel="y (mm)")
                fig.colorbar(im, ax=ax, shrink=0.7)
    ax = axes[2]
    ax.bar(range(4), [r["rmse_ns"] for r in report["cases"].values()], color="#196e81")
    ax.axhline(report["zero_rmse_ns"], ls="--", color="#ae5318", label="Zero delay")
    ax.set_xticks(range(4), list(schemes), rotation=25, ha="right")
    ax.set(title="Held-out delay RMSE (ns)", ylim=(0, None))
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(OUT / "delft.png", dpi=140)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
