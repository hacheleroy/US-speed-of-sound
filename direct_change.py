"""Amortized change posterior from paired RF, with an explicit calibration loss."""

from pathlib import Path
import tempfile, sys, json
import numpy as np
from scipy.special import softmax
import torch
from torch import nn
import matplotlib.pyplot as plt
from multivariate_rf import (
    TRAIN,
    OUT,
    D,
    TAU,
    STEP,
    ROI,
    pulse,
    local,
    maps,
    noisy,
    compile_solver,
    simulate,
    generate,
    simulate_all,
    paired_cache,
    cache,
    learn,
    coords,
    weights,
    extra,
    batch,
    fit,
    posterior,
    intervals,
    candidates,
    conditional,
    reduce_rf,
    pad,
    summarize,
)


def fresh():
    rng = np.random.default_rng(790)
    return [(312 + i, 8 + i % 6, float(rng.uniform(8, 95))) for i in range(24)]


def simulate_fresh(root):
    with tempfile.TemporaryDirectory() as folder:
        solver = compile_solver(folder)
        for i, j, amp in fresh():
            f = root / f"pair79_{i}.npy"
            if not f.exists():
                np.save(
                    f,
                    np.stack(
                        [
                            pulse(solver, j, "Unseen", s * amp / 60, background=i)
                            for s in [-1, 1]
                        ]
                    ),
                )


def heldout(root, stress=False):
    base = np.load(root / "rf72_Unseen_-1.npy")[0]
    raw = np.stack([np.load(root / f"pair79_{i}.npy") for i, _, _ in fresh()])
    x, z, _ = maps(STEP, 75200)
    delta = 2 * np.repeat(
        np.stack([local(x, z, j)[ROI].ravel() for _, j, _ in fresh()]), 2, 0
    )
    truth = np.repeat([a for _, _, a in fresh()], 2)
    rng = np.random.default_rng(7900)
    d = rng.uniform(-0.45, 0.45, len(truth))
    snr = rng.uniform(5, 30, len(truth))
    xs = [
        noisy(
            (raw[:, i, 1:] - base).reshape(-1, 4, 8, 12),
            d,
            snr,
            7901 + i * int(stress),
            True,
        )
        for i in [0, 1]
    ]
    return (xs, d, delta), truth


def features(f, op, xs, name):
    # No true change, position or delay enters the encoder.
    y, h, A, mid = reduce_rf(op, xs, TAU)
    m, _, _ = conditional(mid, op.b[:, :D], op.c[:D, :D] / 2, np.eye(len(A)))
    w = softmax(m, axis=1)
    y = (y * w[:, :, None]).sum(1)
    orth = (h * w).sum(1)
    grid, a = candidates()
    basis = grid[::41]
    b = f.encode(f.offset + 60 * basis) @ A
    norm = np.linalg.norm(b, axis=1).clip(1e-8)
    power = np.linalg.norm(y, axis=1, keepdims=True).clip(1e-8)
    cos = (y @ b.T) / norm / power
    vec = power / norm
    rel = np.broadcast_to(orth[:, None], cos.shape)
    # Sign symmetry is enforced by evaluating both orders together.
    return np.stack(
        [
            cos,
            np.log(vec),
            rel,
            np.log(np.broadcast_to(power, cos.shape)),
            np.broadcast_to(np.log(norm), cos.shape),
        ],
        -1,
    )


def descriptors(x):
    cos, ratio, orth, energy, norm = x.unbind(2)
    a = torch.linspace(-1, 1, 41, dtype=x.dtype)
    u = cos[:, :, None] * a
    mag = a.abs().expand_as(u)
    best = cos.abs().amax(1, keepdim=True).expand_as(cos)
    return torch.stack(
        [u, mag, u.abs()]
        + [
            v[:, :, None].expand_as(u)
            for v in [
                cos.abs(),
                cos.abs() - best,
                ratio.clamp(-5, 5),
                orth / 5,
                energy / 5,
                norm / 5,
            ]
        ],
        -1,
    )


def targets(delta, truth):
    # Score the joint discrete posterior with smooth spatial and amplitude labels.
    grid, a = candidates()
    b = grid[::41]
    t = delta / 60
    overlap = t @ b.T
    rho = overlap / np.linalg.norm(t, axis=1)[:, None] / np.linalg.norm(b, axis=1)
    label = (
        softmax((rho - 1) * 15, axis=1)[:, :, None]
        * softmax(-0.5 * ((a[:41] - truth[:, None]) / 5) ** 2, axis=1)[:, None, :]
    )
    projected = (overlap / (t * t).sum(1, keepdims=True))[:, :, None] * a[:41]
    return label.reshape(len(t), -1), projected.reshape(len(t), -1)


def calibration(p, proj, truth):
    # Smooth probability integral transform with a 2 m/s transition.
    ranks = (p * torch.sigmoid((truth[:, None] - proj) / 2)).sum(1)
    q = torch.arange(1, 10, dtype=p.dtype) / 10
    return ((torch.sigmoid((q[:, None] - ranks) / 0.03).mean(1) - q) ** 2).mean()


def network():
    return nn.Sequential(
        nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def train(dataset, penalty):
    torch.manual_seed(79)
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.009)
    x, d, y = [np.concatenate(v) for v in zip(*dataset)]
    label, proj = targets(d, y)
    # Include exactly reversed pairs in the calibration term.
    h = descriptors(torch.Tensor(x))
    lab, proj, y = map(torch.Tensor, [label, proj, y])
    hist = []
    for step in range(420):
        i = torch.randint(len(y), (48,))
        lp = net(h[i]).reshape(len(i), -1).log_softmax(1)
        nll = -(lab[i] * lp).sum(1).mean()
        pit = calibration(
            lp.exp().repeat(2, 1),
            torch.cat([proj[i], -proj[i]]),
            torch.cat([y[i], -y[i]]),
        )
        loss = nll + penalty * pit
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 30 == 0:
            hist.append([step, float(nll.detach()), float(pit.detach())])
    return net.eval(), hist


@torch.no_grad()
def distribution(net, x):
    return (
        net(descriptors(torch.Tensor(x)))
        .double()
        .reshape(len(x), -1)
        .softmax(1)
        .numpy()
    )


def evaluate(root):
    torch.set_num_threads(1)
    f, operator = learn(root)
    bank = np.stack([coords(k) for k in TRAIN])
    model = lambda n: operator(weights(coords(n), bank))
    params = fit(root, f, model)
    dataset = []
    for n in TRAIN:
        for loader in (extra, batch):
            (xs, _, delta), truth = loader(root, "train", n)
            dataset.append((features(f, model(n), xs, n), delta, truth))
    nets = {}
    out = dict(training={}, padding={}, cases={})
    for tag, penalty in [("Direct", 0), ("Calibrated", 10)]:
        nets[tag], history = train(dataset, penalty)
        out["training"][tag] = dict(
            history=history,
            weights={k: v.tolist() for k, v in nets[tag].state_dict().items()},
        )
    for split, name, data in [
        ("cal", "Linear", extra(root, "cal", "Linear")),
        ("previous", "Unseen", batch(root, "new", "Unseen")),
        ("fresh", "Unseen", heldout(root)),
        ("shift", "Unseen", heldout(root, True)),
    ]:
        (xs, _, delta), truth = data
        op = model(name)
        x = features(f, op, xs, name)
        methods = {}
        for tag in ["Geometry", "Full", *nets]:
            p = (
                distribution(nets[tag], x)
                if tag in nets
                else posterior(f, op, xs, name, params, tag)
            )
            a = intervals(p, delta, truth)
            if split == "cal":
                out["padding"][tag] = pad(a, truth)
            v = summarize(a, truth, out["padding"][tag])
            v["peak_rmse"] = float(np.sqrt(np.mean((p @ candidates()[1] - truth) ** 2)))
            methods[tag] = v
            print(
                split,
                tag,
                *[
                    round(v[k], 4)
                    for k in [
                        "rmse",
                        "crps",
                        "width",
                        "covered",
                        "both",
                        "expanded",
                        "peak_rmse",
                    ]
                ],
                flush=True,
            )
        out["cases"][split] = dict(methods=methods, truth=truth.tolist())
    print(out["padding"])
    (OUT / "direct_change.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, color) in enumerate(
        zip(
            ["Geometry", "Full", "Direct", "Calibrated"],
            ["#687b9a", "#b47648", "#97507b", "#007867"],
        )
    ):
        for b, k, title in zip(
            ax,
            ["rmse", "crps", "covered"],
            ["Local RMSE (m/s)", "Local CRPS (m/s)", "90% coverage (%)"],
        ):
            vals = np.array(
                [
                    out["cases"][n]["methods"][tag][k]
                    for n in ["previous", "fresh", "shift"]
                ]
            )
            b.bar(
                np.arange(3) + 0.18 * (j - 1.5),
                vals * 100 / 48 if k == "covered" else vals,
                0.18,
                label=tag,
                color=color,
            )
            b.set(
                xticks=range(3), xticklabels=["Earlier", "Fresh", "Shift"], title=title
            )
            b.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(90, color="#333333", ls="--", lw=1)
    ax[2].set_ylim(0, 105)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "direct_change.png", dpi=150)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    generate(root, True)
    simulate_all(root)
    paired_cache(root)
    cache(root)
    simulate(root)
    simulate_fresh(root)
    evaluate(root)
