"""One RF likelihood, with a learned B-mode proposal from that same measurement."""

import json, sys
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.ndimage import gaussian_filter
import torch
import matplotlib.pyplot as plt
from moving_support import TRAIN, generate, medium, train, calibration
from neural_scattering import posterior
from joint_bmode import metrics
from wave_prior import C, ROI, OUT, fit_kernel, smooth, basis
from rf_posterior import delays


def bmode(fields):
    tau = delays()[2].reshape(32, -1)
    j = tau.astype(int)
    f = tau - j
    a = np.zeros((len(fields), 32, 1000), complex)
    bins = [15, 20, 25]
    a[:, :, bins] = 2 * fields.reshape(len(fields), 32, 501)[:, :, bins]
    t = np.fft.ifft(a, axis=-1)
    b = np.arange(32)[:, None]
    env = abs((t[:, b, j] * (1 - f) + t[:, b, j + 1] * f).sum(1))
    db = 20 * np.log10((env / env.max(1, keepdims=True).clip(1e-12)).clip(0.01))
    return torch.Tensor(db.reshape(len(db), 1, 22, 37) / 20 + 1)


def templates(Q):
    power = (Q**2).mean(0).ravel()
    local = gaussian_filter(Q**2, (0, 4, 4)).reshape(len(Q), -1)
    return power, 0.2 * power + 0.8 * local * power.sum() / local.sum(1, keepdims=True)


def proposal(pred, bank):
    affinity = np.sqrt(pred) @ np.sqrt(bank / bank.sum(1, keepdims=True)).T
    return 0.15 / len(bank) + 0.85 * softmax(20 * affinity, 1)


def integrate(G, Y, bank, width):
    # For each template, integrate z analytically then average E[q|Y,c,s] over c.
    ll, means = [], []
    for k, a in enumerate(np.sqrt(bank)):
        B = smooth(G * a, width, 1.0)
        v, m = zip(*[posterior(b, Y) for b in B])
        ll.append(np.stack(v, 1))
        z = np.einsum("bc,cbp->bp", softmax(ll[-1], 1), np.stack(m))
        means.append(smooth(z, width, 1.0) * a)
        if k % 10 == 0:
            print(k, flush=True)
    table = np.stack(ll, 1)
    return logsumexp(table, 2), softmax(table, 2), np.stack(means, 1)


def correct(ev, prop, counts):
    r = counts * softmax(ev - np.log(prop), -1)
    return r / r.sum(-1, keepdims=True)


def assess(w, pc, means, q, ids, target):
    p = np.einsum("bs,bsc->bc", w, pc)
    m = np.einsum("bs,bsp->bp", w, means)
    return dict(
        **metrics(p, m, q, ids), joint_tv=(0.5 * abs(w - target).sum(1)).tolist()
    )


def sample(ev, prop, pc, means, q, ids, k, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for e, r, p, m, t, i in zip(ev, prop, pc, means, q, ids):
        counts = rng.multinomial(k, r, size=64)
        w = correct(e, r, counts)
        true = softmax(e)
        rows.append(
            dict(
                joint_tv=0.5 * abs(w - true).sum(1).mean(),
                speed_tv=0.5 * abs((w - true) @ p).sum(1).mean(),
                mae=abs(w @ p @ C - C[i]).mean(),
                relative=np.linalg.norm(w @ m - t, axis=1).mean() / np.linalg.norm(t),
            )
        )
    return {key: [row[key] for row in rows] for key in rows[0]}


def run(raw):
    torch.set_num_threads(1)
    Q = np.array([medium(i)[2][ROI] for i in range(len(raw))])
    q = Q.reshape(len(Q), -1)
    idx = np.arange(len(raw)) % 5
    width = fit_kernel(Q[:TRAIN])
    full = basis().reshape(5, 3, 4, 8, -1)
    x = torch.stack([bmode(raw[:, j]) for j in range(2)], 1)
    net, curve = train(x[:TRAIN].flatten(0, 1), np.repeat(q[:TRAIN], 2, axis=0))
    power, bank = templates(Q[:TRAIN])
    out = dict(loss=curve, rows=[])
    for j in (0, 1):
        G, Y = calibration(full, raw[:, j], list(range(4)), idx, q[:TRAIN])
        with torch.no_grad():
            prop = proposal(net(x[TRAIN:, j]).double().softmax(1).numpy(), bank)
        ev, pc, means = integrate(G, Y, bank, width)
        target = softmax(ev, 1)
        args = pc, means, q[TRAIN:], idx[TRAIN:]
        row = dict(proposal=prop.tolist(), target=target.tolist())
        row["exact"] = assess(target, *args, target)
        row["reuse"] = assess(softmax(ev + np.log(prop), 1), *args, target)
        _, p, m = integrate(G, Y, power[None], width)
        row["pooled"] = metrics(p[:, 0], m[:, 0], *args[-2:])
        for k in (8, 16, 32):
            for name, r in [
                ("uniform", np.ones_like(prop) / len(bank)),
                ("guided", prop),
            ]:
                row[name + str(k)] = sample(ev, r, *args, k, 600 + k + j)
        out["rows"].append(row)
        for key in list(row)[2:]:
            print(
                j,
                key,
                {
                    a: round(np.mean(b), 5)
                    for a, b in row[key].items()
                    if a in ("mae", "relative", "joint_tv", "speed_tv", "bits")
                },
                flush=True,
            )
    (OUT / "shared_emissions.json").write_text(json.dumps(out, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.55), layout="constrained")
    for j, row in enumerate(out["rows"]):
        for a, key, title in zip(
            ax[:2], ["mae", "relative"], ["Speed MAE (m/s)", "Relative map error"]
        ):
            names = ["pooled", "exact", "reuse"]
            a.bar(
                np.arange(3) + 0.36 * (j - 0.5),
                [np.mean(row[n][key]) for n in names],
                0.35,
                color=["#4683ab", "#ce7742"][j],
                label=["2%", "15%"][j],
            )
            a.set(
                xticks=range(3), xticklabels=["Pooled", "Exact", "Reuse"], title=title
            )
        for n, color in zip(["uniform", "guided"], ["#687887", "#007c68"]):
            ks = [8, 16, 32]
            ax[2].plot(
                ks,
                [np.mean(row[n + str(k)]["joint_tv"]) for k in ks],
                ["o-", "s--"][j],
                color=color,
                label=n.title() + " " + ["2%", "15%"][j],
            )
    ax[0].set_ylim(0, 7.2)
    ax[0].legend(frameon=False, loc="upper left", ncol=2)
    ax[2].set(
        xticks=ks, xlabel="Proposal draws", title="Joint total variation", ylim=(0, 1)
    )
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "shared_emissions.png", dpi=165)


if __name__ == "__main__":
    run(generate(sys.argv[1]))
