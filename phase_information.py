"""Receive phase likelihood and conditional information at fixed echo time."""

import json
import numpy as np
from scipy.special import i0e, i1e
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from depth_speed import GRID, BASE, C, OFFSETS, OUT

TREES = {"Adjacent": np.arange(8), "Wide": np.array([0, 4, 1, 5, 2, 6, 3, 7])}
DEPTH = [12, 20, 28, 36]


def edges(x, order):
    z = x[..., order, :]
    return z[..., 1:, :] * z[..., :-1, :].conj()


def phase(t, c):
    # Tx and the common time reference drop out of a receive difference.
    p = t["center"] + t["depth"] * t["normal"] * (c[:, None] / C)
    time = np.linalg.norm(p[:, None] - t["rx"], axis=-1) / c[:, None]
    return 2 * np.pi * t["freq"][None, :, None] * time[:, None, :]


def tile(t, order):
    y = t["y"]
    if (abs(y) == 0).any():
        raise ValueError("Undefined channel phase")
    a = phase(t, GRID)
    u = edges(y / abs(y) * np.exp(1j * a[BASE, ..., None]), order)
    screen = np.exp(1j * np.diff((a - a[BASE])[..., order], axis=-1))
    # Central derivative in rad/(m/s). The frequency factor converts a
    # per-edge delay into phase and is independent of emission.
    da = np.diff(phase(t, np.array([C - 0.01, C + 0.01]))[..., order], axis=-1)
    g = (da[1] - da[0]) / 0.02
    n = t["normal"]
    x = t["rx"][order] @ np.array([n[1], -n[0]])
    b = 2 * np.pi * t["freq"][:, None] * np.diff(x)
    return dict(u=u, screen=screen, g=g, b=b)


def estimate(samples, prior=24):
    # Shape [training file x site x emission, frequency, edge].
    m = samples.sum(0) / (len(samples) + prior)
    r = abs(m)
    k = np.array(
        [brentq(lambda z: i1e(z) / i0e(z) - x, 0, 500) for x in r.flat]
    ).reshape(r.shape)
    return np.angle(m), k


def information(k, g, b):
    # Weighted projection away from an unknown linear receive delay.
    w = k * i1e(k) / i0e(k)
    total = np.sum(w * g * g)
    a = np.sum(w * g * b) / max(np.sum(w * b * b), 1e-30)
    efficient = np.sum(w * (g - a * b) ** 2)
    return np.array([total, efficient])


def gain(u, mu, k):
    # Pointwise log likelihood relative to an independent uniform edge.
    return k * (u * np.exp(-1j * mu)).real - (np.log(i0e(k)) + k)


def scan(rows, mu, k):
    F = 2 * sum(information(k, r["g"], r["b"]) for r in rows)
    # First two emissions for estimation, other two for prediction.
    values = []
    for off in OFFSETS:
        summ = 0
        for r in rows:
            p = r["screen"] * r["screen"][BASE + off // 5].conj()
            y = r["u"][None] * p[..., None]
            summ += gain(y, mu[..., None], k[..., None]).sum((1, 2))
        values.append(summ)
    curve = np.stack(values)
    i = curve[:, :, :2].sum(-1).argmax(1)
    current = i[1]
    test = curve[1, :, 2:].sum(-1) / (len(rows) * 2 * k.size)
    speed = GRID[i]
    return dict(
        fisher=F.tolist(),
        bound=float(1 / np.sqrt(F[0])),
        native=float(speed[1]),
        shifts=(speed - speed[1]).tolist(),
        edge=bool(current in (0, len(GRID) - 1)),
        nominal=float(test[BASE]),
        chosen=float(test[current]),
        kappa=float(k.mean()),
        profile=np.round(curve[1, :, :2].sum(-1), 5).tolist(),
    )


def summarize(rows):
    err = np.asarray([r["shifts"] for r in rows])[:, [0, 2]] - [-40, 40]
    return dict(
        **{
            key: float(np.mean([r[key] for r in rows]))
            for key in ["nominal", "chosen", "edge", "bound", "kappa"]
        },
        information=np.mean([r["fisher"] for r in rows], 0).tolist(),
        shift_rmse=float(np.sqrt((err**2).mean()))
    )


def run():
    from speckle_rf import DIR

    prev = json.loads((OUT / "local_spectrum.json").read_text())
    output = {}
    for name, records in prev["files"].items():
        output[name] = {}
        data = {}
        for key in records:
            with np.load(DIR / (key + "field.npz")) as source:
                data[key] = [
                    {
                        s: source[s][j, 0]
                        for s in ["y", "center", "normal", "depth", "rx", "freq"]
                    }
                    for j in range(24)
                ]
        for label, order in TREES.items():
            cache = {
                key: [tile(t, order) for t in items] for key, items in data.items()
            }
            files = {key: [] for key in cache}
            tied = {key: [] for key in cache}
            for d in range(4):
                sl = slice(6 * d, 6 * d + 6)
                for key in cache:
                    pool = np.concatenate(
                        [
                            t["u"][..., :2].transpose(2, 0, 1)
                            for other, rows in cache.items()
                            if other != key
                            for t in rows[sl]
                        ]
                    )
                    mu, k = estimate(pool)
                    files[key].append(scan(cache[key][sl], mu, k))
                    # Post hoc control for fitting too many circular parameters.
                    z = np.broadcast_to(pool.mean((1, 2), keepdims=True), pool.shape)
                    tied[key].append(scan(cache[key][sl], *estimate(z)))
            stats = [summarize([r[d] for r in files.values()]) for d in range(4)]
            output[name][label] = dict(
                files=files,
                summary=stats,
                pooled=tied,
                pooled_summary=[
                    summarize([r[d] for r in tied.values()]) for d in range(4)
                ],
            )
            print(
                name,
                label,
                [
                    (
                        r["information"][0],
                        r["bound"],
                        r["nominal"],
                        r["chosen"],
                        r["shift_rmse"],
                    )
                    for r in stats
                ],
                flush=True,
            )
    (OUT / "phase_information.json").write_text(json.dumps(output, allow_nan=False))
    plot(output)


def plot(output):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for name, col in zip(output, ["#8b527d", "#b36a21", "#007971"]):
        for label, mark, ls in [("Adjacent", "o", "-"), ("Wide", "s", "--")]:
            r = output[name][label]["summary"]
            for a, val in zip(
                ax,
                [
                    [v["information"][0] for v in r],
                    [v["nominal"] for v in r],
                    [v["shift_rmse"] for v in r],
                ],
            ):
                a.plot(
                    DEPTH,
                    val,
                    color=col,
                    marker=mark,
                    ls=ls,
                    label=name + " / " + label.lower(),
                )
    ax[0].set_yscale("log")
    ax[1].axhline(0, color="#687381", ls=":")
    for a, title, unit in zip(
        ax,
        [
            "A   Conditional information",
            "B   Held-out phase at 1540 m/s",
            "C   Matched perturbations",
        ],
        [
            r"Fisher information $(\mathrm{s/m})^2$",
            "Log gain (nats per edge)",
            "Shift RMSE (m/s)",
        ],
    ):
        a.set(xticks=DEPTH, xlabel="Depth (mm)", ylabel=unit)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "phase_information.png", dpi=165)


if __name__ == "__main__":
    run()
