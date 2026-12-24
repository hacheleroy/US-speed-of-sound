"""P4. One simulated acquisition decision based only on the first six firings."""

import sys
import numpy as np, torch
from .generate import ANCHOR, FREE, Velocity, features, pack, draw, score, mask
from .study import OUT, save, paired, Path
import json


def choose(samples):
    # Linearized vertical pulse-echo delay fluctuation at 26 mm, in ns.
    # Prior covariance from the model. The fixed 25 ns design noise is a proxy.
    delta = samples - samples.mean(0)
    projection = -2e6 * 1.3208 * delta[:, 1:21].sum(1) / 1540**2
    a = np.stack([np.interp(FREE, np.linspace(0, 179, 32), p) for p in projection])
    cov = a.T @ a / (len(a) - 1)
    picks = []
    gains = []
    for _ in range(6):
        v = cov.diagonal().copy()
        v[picks] = -1
        i = int(v.argmax())
        picks.append(i)
        gains.append(float(0.5 * np.log1p(v[i] / 25**2)))
        cov -= np.outer(cov[:, i], cov[i]) / (cov[i, i] + 25**2)
    return np.sort(np.r_[ANCHOR, FREE[picks]]), sum(gains)


def run(folder):
    torch.set_num_threads(2)
    states, scale = torch.load(folder / "generators.pt", weights_only=True)
    net = Velocity(24)
    net.load_state_dict(states["flow"])
    net.eval()
    r, y, b = pack(folder, "test")
    init = np.load(folder / "flow-6.npy")
    q = json.loads((OUT / "generative.json").read_text())["budgets"]["12"]["flow"][
        "scale90"
    ]
    rng = np.random.default_rng(430)
    selections = [choose(s) for s in init]
    groups = {"uniform": [mask(12)] * len(y), "active": [s[0] for s in selections]}
    groups.update(
        {f"random{i}": [mask(12, rng) for _ in range(len(y))] for i in range(8)}
    )
    report = {}
    errors = {}
    for name, txs in groups.items():
        u = torch.cat(
            [features(r[i : i + 1], tx, b[i : i + 1]) for i, tx in enumerate(txs)]
        )
        pred = draw(net, "flow", u, b, scale)
        if name == "uniform":
            np.testing.assert_allclose(
                pred, np.load(folder / "flow-12.npy"), atol=0.001
            )
        v = score(y, pred, q)
        e = pred.mean(1) - y
        errors[name] = np.sqrt(
            np.mean((e - e.mean((1, 2), keepdims=True)) ** 2, (1, 2))
        )
        report[name] = dict(
            v, tx=np.array(txs).tolist(), per_map_centered=errors[name].tolist()
        )
        print(name, v["rmse"], v["centered_rmse"], v["coverage90"])
    rr = [k for k in groups if k.startswith("random")]
    means = {
        k: float(np.mean([report[s][k] for s in rr]))
        for k in ["rmse", "coverage90", "width", "crps", "centered_rmse"]
    }
    # Average random-policy squared errors per case before bootstrapping phantoms.
    errors["random"] = np.sqrt(np.mean([errors[k] ** 2 for k in rr], 0))
    diff = {
        name: paired({"per_map_rmse": errors["active"]}, {"per_map_rmse": errors[name]})
        for name in ["uniform", "random"]
    }
    save(
        "active",
        dict(
            policies=report,
            random_mean=means,
            centered_paired=diff,
            proxy_gain_nats=[v for _, v in selections],
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
