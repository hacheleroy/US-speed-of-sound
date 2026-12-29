"""Variable scatterer support. Infer a spatial amplitude prior from auxiliary B-mode."""

import json, tempfile, sys
from pathlib import Path
import numpy as np
from wave_prior import (
    C,
    H,
    ROI,
    PEAK,
    LEVELS,
    OUT,
    TX,
    RX,
    lens,
    maps,
    compile_solver,
    basis,
    real,
    fit_kernel,
    smooth,
)
from joint_bmode import MAIN, AUX, metrics
from neural_scattering import posterior, SHAPE
import torch
from torch import nn
from scipy.special import softmax
import matplotlib.pyplot as plt

TRAIN = 50
N = 80


def medium(i):
    x, z, _ = maps(H, 5500)
    rng = np.random.default_rng(59100 + i)
    q = np.zeros_like(x)
    # One random, elongated cluster, or two in the final out-of-family split.
    groups = 1 if i < 70 else 2
    for m in range(groups):
        cx = rng.uniform(-1.85, 1.85) if groups == 1 else (-1) ** m * 1.65
        cz = rng.uniform(5.75, 7.25)
        angle = rng.uniform(-0.75, 0.75)
        pts = rng.uniform(-1, 1, (15 if groups == 1 else 8, 2)) * [1.05, 0.34]
        pts = pts @ np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        for a, b in pts:
            q += rng.choice([-1.0, 1.0]) * np.exp(
                -0.5 * ((x - cx - a) ** 2 + (z - cz - b) ** 2) / 0.16**2
            )
    q[abs(q) < 1e-5] = 0
    return x, z, q / abs(q).max()


def simulate(solver, i):
    x, z, q = medium(i)
    nz, nx = x.shape
    dt = H / 5
    t = np.arange(1000) * dt
    r = (np.pi * (t - 1.6)) ** 2
    pulse = (1 - 2 * r) * np.exp(-r)
    cb = (C[i % 5] + PEAK * lens(x, z)) / 1000
    k = (cb * dt / H) ** 2
    edge = np.minimum(10 - abs(x), 10 - abs(z - 4))
    sponge = dt * 7 * np.maximum(1 - edge / 2.5, 0) ** 3
    sensor = lambda d: np.rint((10 + d) / H + nx * round(6 / H)).astype(np.int32)
    y = np.empty((len(TX), 4, len(RX), len(t)), dtype=np.float32)
    solver(
        nx,
        nz,
        len(t),
        len(TX),
        len(RX),
        sensor(TX),
        sensor(RX),
        *[
            np.ascontiguousarray(v, dtype=np.float32)
            for v in [pulse, k, q, sponge, LEVELS]
        ],
        y,
    )
    return (
        np.fft.rfft(y[:, 2:].astype(float) - y[:, 0:1], axis=-1)
        .transpose(1, 0, 2, 3)
        .astype(np.complex64)
    )


def generate(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        f = compile_solver(d)
        for i in range(N):
            p = folder / f"support_{i}.npy"
            if not p.exists():
                np.save(p, simulate(f, i))
            if i % 5 == 4:
                print(i + 1, flush=True)
    return np.stack([np.load(folder / f"support_{i}.npy") for i in range(N)])


def bmode(fields):
    # Only auxiliary emissions. Full-band coherent DAS at a fixed 1540 m/s.
    from rf_posterior import delays

    tau = delays()[2].reshape(4, 8, -1)[AUX].reshape(16, -1)
    j = tau.astype(int)
    f = tau - j
    a = np.zeros((len(fields), 16, 1000), np.complex64)
    a[:, :, :501] = fields[:, AUX].reshape(len(fields), 16, 501)
    a[:, :, 1:500] *= 2
    t = np.fft.ifft(a, axis=-1)
    b = np.arange(16)[:, None]
    env = abs((t[:, b, j] * (1 - f) + t[:, b, j + 1] * f).sum(1))
    db = 20 * np.log10((env / env.max(1, keepdims=True).clip(1e-12)).clip(0.01))
    return torch.Tensor(db.reshape(len(db), 1, 22, 37) / 20 + 1)


def train(x, q):
    # Target is a probability mass over the image, proportional to expected q^2.
    torch.manual_seed(591)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 5, dilation=2, padding=4),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
        nn.Upsample(size=SHAPE, mode="bilinear", align_corners=True),
        nn.Flatten(),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    energy = torch.Tensor(q**2)
    target = energy / energy.sum(1, keepdim=True)
    curve = []
    for step in range(360):
        ids = torch.randint(len(x), (12,))
        obj = -(target[ids] * net(x[ids]).log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        obj.backward()
        opt.step()
        if step % 20 == 0:
            curve.append(obj.item())
    return net.eval(), curve


def estimate(G, Y, scales, width):
    probs = []
    means = []
    for y, a in zip(Y, scales):
        # q = diag(a) S z. S is symmetric with zero padding.
        B = smooth(G * a, width, 1.0)
        ll, m = zip(*[posterior(b, y[None]) for b in B])
        w = softmax(np.ravel(ll))
        probs.append(w)
        means.append(smooth(w @ np.concatenate(m), width, 1.0) * a)
    return np.array(probs), np.array(means)


def center(power):
    z, x = np.indices(SHAPE)
    coords = H * np.stack([x.ravel(), z.ravel()], 1)
    return power @ coords / power.sum(1, keepdims=True).clip(1.0e-20)


def calibration(full, fields, shots, idx, train_q):
    op = full[:, :, shots].reshape(5, 3, 8 * len(shots), -1)
    fit = np.stack([op[i] @ v for i, v in zip(idx[:TRAIN], train_q)])
    obs = (
        fields[:, shots][..., [15, 20, 25]]
        .transpose(0, 3, 1, 2)
        .reshape(len(fields), 3, 8 * len(shots))
        .astype(complex)
    )
    gain = (fit.conj() * obs[:TRAIN]).sum((0, 2)) / (abs(fit) ** 2).sum((0, 2))
    noise = np.sqrt(
        np.mean(abs(obs[:TRAIN] - gain[:, None] * fit) ** 2, axis=(0, 2)) / 2
    )
    A = op * (gain / noise)[None, :, None, None]
    G = np.concatenate(
        [
            A.real.reshape(5, -1, train_q.shape[1]),
            A.imag.reshape(5, -1, train_q.shape[1]),
        ],
        1,
    )
    Y = real(obs[TRAIN:] / noise[:, None])
    return G, Y


def evaluate(raw):
    torch.set_num_threads(1)
    Q = np.array([medium(i)[2][ROI] for i in range(len(raw))])
    q = Q.reshape(len(Q), -1)
    train_q = q[:TRAIN]
    idx = np.arange(len(raw)) % 5
    width = fit_kernel(Q[:TRAIN])
    full = basis().reshape(5, 3, 4, 8, -1)
    x = torch.stack([bmode(raw[:, j]) for j in range(2)], 1)
    net, curve = train(x[:TRAIN].flatten(0, 1), np.repeat(train_q, 2, axis=0))
    power = np.mean(train_q**2, axis=0)
    T = q[TRAIN:]
    target = center(T**2)
    rows = []
    for j in range(2):
        G, Y = calibration(full, raw[:, j], MAIN, idx, train_q)
        G4, Y4 = calibration(full, raw[:, j], list(range(4)), idx, train_q)
        with torch.no_grad():
            pred = net(x[TRAIN:, j]).softmax(1).numpy() * power.sum()
        # Pair a wrong image at identical speed, keeping one/two clusters separate.
        other = (
            np.arange(len(T)).reshape(-1, 10)[:, [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]].ravel()
        )
        row = {}
        for tag, var in [
            ("Pooled", np.broadcast_to(power, T.shape)),
            ("B-mode", pred),
            ("Wrong image", pred[other]),
            ("All RF", np.broadcast_to(power, T.shape)),
        ]:
            if tag in ("Pooled", "All RF"):
                from neural_scattering import predict

                amp = np.sqrt(power)

                def operator(a, adj):
                    return (
                        smooth(a * amp, width, 1.0)
                        if adj
                        else amp * smooth(a, width, 1.0)
                    )

                p, m = (
                    predict(G4, Y4, operator)
                    if tag == "All RF"
                    else predict(G, Y, operator)
                )
            else:
                p, m = estimate(G, Y, np.sqrt(var), width)
            r = metrics(p, m, T, idx[TRAIN:])
            r["distance"] = np.linalg.norm(center(var) - target, axis=1).tolist()
            r["overlap"] = np.sum(np.sqrt(var * T**2), axis=1).tolist()
            r["overlap"] = (
                np.array(r["overlap"]) / np.sqrt(var.sum(1) * (T**2).sum(1))
            ).tolist()
            row[tag] = r
            print(
                j,
                tag,
                [
                    np.mean(r[k])
                    for k in ("mae", "bits", "relative", "distance", "overlap")
                ],
                flush=True,
            )
        rows.append(row)
        if j == 0:
            example = [
                T[0].reshape(SHAPE),
                x[TRAIN, j, 0].numpy(),
                np.sqrt(pred[0]).reshape(SHAPE),
            ]
    data = dict(curve=curve, rows=rows, width=width)
    (OUT / "moving_support.json").write_text(json.dumps(data, allow_nan=False))
    plot(data, example)


def plot(data, example):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for a, z, label, cmap in zip(
        ax[0],
        example,
        ["True contrast", "Auxiliary B-mode", "Conditional RMS"],
        ["RdBu_r", "gray", "viridis"],
    ):
        a.imshow(
            z,
            cmap=cmap,
            extent=(-3.6, 3.6, 8.6, 4.4),
            aspect="auto",
            **({"vmin": -1, "vmax": 1} if cmap == "RdBu_r" else {}),
        )
        a.set(title=label, xlabel="Lateral (mm)", ylabel="Depth (mm)")
    for a, k, title in zip(
        ax[1],
        ["distance", "mae", "relative"],
        ["Centroid error (mm)", "Speed MAE (m/s)", "Relative map error"],
    ):
        for i, (tag, c) in enumerate(
            zip(data["rows"][0], ["#778eaa", "#007968", "#b56c32", "#7253a7"])
        ):
            a.bar(
                np.arange(2) + 0.21 * (i - 1.5),
                [np.mean(r[tag][k]) for r in data["rows"]],
                0.2,
                color=c,
                label=tag,
            )
        a.set(xticks=[0, 1], xticklabels=["2%", "15%"], xlabel="Contrast", title=title)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "moving_support.png", dpi=165)


if __name__ == "__main__":
    evaluate(generate(sys.argv[1] if len(sys.argv) > 1 else "support_cache"))
