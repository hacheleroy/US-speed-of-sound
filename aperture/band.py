"""Width ablation at fixed Tx and Rx, plus an independent reflector control."""

import ctypes as ct
from pathlib import Path
import tempfile, subprocess, sys, json
import numpy as np
import torch
import matplotlib.pyplot as plt
from nvraw import data
from nvraw.focus import E, X, Z, FS, FC, load
from nvraw.point import Correction
from nvraw.metrics import describe, paired
from .data import ROWS, ids
from .study import centered, representation

OUT = Path("results/band")
TX = data.TX.astype("i")


def times():
    x, z = np.meshgrid(X, Z)
    return np.ascontiguousarray(
        np.hypot(
            x.reshape(-1, 1, 1) + np.arange(-8, 9)[None, :, None] * 0.15 - E,
            z.clip(0.1).reshape(-1, 1, 1),
        )
        / 1.54,
        dtype="f",
    )


def reference(q, t0, t):
    i, j = np.arange(30)[:, None], np.arange(180)[None, :]
    rows = []
    for a, b in zip(t, t[::-1]):
        tau = a[TX, None] + b
        s = (tau - t0) * FS
        k = np.floor(s).astype(int).clip(0, 1022)
        v = q[i, k, j] + (s - k) * (q[i, k + 1, j] - q[i, k, j])
        rows.append(
            (v * np.exp(2j * np.pi * FC * tau) * ((s >= 0) & (s < 1023))).mean(1)
        )
    return np.array(rows)


def prepare(folder):
    data.ROWS.clear()
    data.ROWS.update({k: v for k, v in ROWS.items() if v["split"] != "cal"})
    data.fetch(folder, "all")
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "band.so"
        subprocess.run(
            [
                "g++",
                "-fPIC",
                "-shared",
                "-fopenmp",
                "-O3",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        op = ct.CDLL(str(so)).band
        arr = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
        op.argtypes = [
            ct.c_int,
            ct.c_int,
            arr("i"),
            arr("complex64"),
            ct.c_float,
            arr("f"),
            arr("complex64"),
        ]
        op.restype = None
        t = times()
        for key in data.ROWS:
            dst = folder / f"band{key}.npz"
            if dst.exists():
                continue
            data.validate(folder / f"{key}.h5", key)
            q, y, t0 = load(folder, key)
            out = np.empty((1024, 17, 30), "complex64")
            assert q.shape == (30, 1024, 180)
            op(len(t), 17, TX, q, t0, t, out)
            idx = [75, 380, 774, 1010]
            ref = np.stack([reference(q, t0, t[p]) for p in idx])
            check = np.linalg.norm(out[idx] - ref) / np.linalg.norm(ref)
            assert check < 0.001 and np.isfinite(out).all()
            np.savez(dst, y=y, r=out.reshape(32, 32, 17, 30), check=check)
            print(key, check)


def fit(x, y, n):
    preds = []
    for seed in (117, 118, 119):
        torch.manual_seed(seed)
        m = Correction(68)
        opt = torch.optim.AdamW(m.parameters(), lr=0.002)
        gen = torch.Generator().manual_seed(seed)
        for epoch in range(40):
            if epoch == 30:
                opt.param_groups[0]["lr"] = 0.0006
            for i in torch.randperm(n, generator=gen).split(8):
                out = m(x[i])[:, 0]
                loss = (
                    (out - out.mean((1, 2), keepdim=True) - torch.tensor(y[i]) / 10)
                    .square()
                    .mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            preds.append(centered(m.eval()(x[n:])[:, 0].numpy()) * 10)
    return np.mean(preds, 0)


def reflect(speed, rho):
    # 1-D reflector line at 28 mm. Straight rays through a uniform medium.
    # Both focusing and propagation retain the actual Tx and Rx positions.
    x = np.arange(-32, 33) * 0.15
    d = np.hypot(x[:, None] - E, 28)
    h = (
        np.exp(2j * np.pi * FC * d / 1.54)
        @ np.exp(-2j * np.pi * FC * d.T / (speed / 1000))
        / len(E)
    )
    ht = (
        np.exp(2j * np.pi * FC * d[:, TX] / 1.54)
        @ np.exp(-2j * np.pi * FC * d[:, TX].T / (speed / 1000))
        / len(TX)
    )
    return (ht * rho) @ h.T


def speckle():
    g = np.random.default_rng(1287)
    rows = []
    for _ in range(64):
        rho = lambda: (g.normal(size=65) + 1j * g.normal(size=65)) / np.sqrt(2)
        a, b = rho(), rho()
        base = reflect(1540, a)
        others = [reflect(1540, b), reflect(1560, a), reflect(1560, b)]
        # Absolute complex correlation removes a global phase and gain.
        row = []
        for w in (1, 5, 17):
            i, j = np.indices(base.shape)
            mask = (
                (abs(i - j) <= w - 1)
                & ((i - j) % 2 == 0)
                & (i + j >= 16)
                & (i + j <= 112)
            )
            f = base[mask]
            row.append(
                [
                    float(
                        abs(np.vdot(f, z[mask]))
                        / (np.linalg.norm(f) * np.linalg.norm(z[mask]))
                    )
                    for z in others
                ]
            )
        rows.append(row)
    return np.median(rows, 0).tolist()


def main(folder):
    torch.set_num_threads(2)
    prepare(folder)
    keys = ids("train") + ids("test")
    ds = [dict(np.load(folder / f"band{k}.npz")) for k in keys]
    y = centered(np.stack([d["y"] for d in ds]))
    n = len(ids("train"))
    r = np.stack([d["r"] for d in ds])
    rows = {"flat": describe(y[n:], 0.0)}
    maps = []
    x = representation(r)
    for w in [1, 5, 17]:
        keep = torch.tensor(np.tile(abs(np.arange(-8, 9)) <= w // 2, 4))
        pred = fit(x * keep[None, :, None, None], y, n)
        rows[w] = describe(y[n:], pred)
        rows[w]["rms"] = float(np.sqrt(np.mean(pred**2)))
        maps.append(pred[0])
        print(w, rows[w]["rmse"])
    sp = speckle()
    result = dict(
        train=keys[:n],
        test=keys[n:],
        max_check=float(max(d["check"] for d in ds)),
        scores=rows,
        wide_minus_diagonal=paired(rows[17], rows[1]),
        wide_minus_flat=paired(rows[17], rows["flat"]),
        speckle_columns=["reflectivity", "speed", "both"],
        correlation=sp,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.3), layout="constrained")
    for a, p, title in zip(
        ax[:2], [y[n], maps[-1]], [f"Reference {keys[n]}", "17 offsets"]
    ):
        im = a.imshow(p, cmap="RdBu_r", vmin=-25, vmax=25)
        a.set_title(title)
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(im, ax=ax[:2], shrink=0.6, label="Contrast (m/s)")
    a = ax[2]
    for j, w in enumerate([1, 5, 17]):
        a.scatter(
            np.arange(12),
            np.array(rows[w]["per_map_rmse"]) - rows["flat"]["per_map_rmse"],
            s=20,
            label=str(w),
            color=["#b19969", "#337482", "#cd4d36"][j],
        )
    a.axhline(0, color="k", ls=":")
    a.set_ylim(top=3.35)
    a.legend(ncol=3, fontsize=7, loc="upper center")
    a.set(
        title="NV simulations", ylabel="RMSE minus flat (m/s)", xlabel="Test map index"
    )
    for i, k in enumerate(["Speckle", "Speed", "Both"]):
        ax[3].plot(
            [1, 5, 17],
            np.array(sp)[:, i],
            "o-",
            label=k,
            color=["#337482", "#cd4d36", "#b19969"][i],
        )
    ax[3].set(
        title="Reflector control",
        ylim=(0, 1.02),
        ylabel="Median correlation magnitude",
        xlabel="Offsets",
        xticks=[1, 5, 17],
    )
    ax[3].legend(fontsize=8)
    for a in ax[2:]:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "band.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
