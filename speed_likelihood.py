"""Forward RF density given speed modes, with unlabeled cross-phantom adaptation."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, softmax
import matplotlib.pyplot as plt
from channel_response import (
    generate,
    fields,
    N,
    TRAIN,
    TEST,
    OUT,
    TAU,
    real,
    rotate,
    noisy,
    HIDDEN,
    native,
    PHANTOMS,
    reference,
)


def pack(x):
    return np.column_stack((real(x[:, ~HIDDEN]), real(x[:, HIDDEN])))


D = 2 * 12 * int((~HIDDEN).sum())


def cov(x):
    return x.T @ x / len(x)


class Forward:
    """z ~ N(0,I), aligned RF | z ~ N(center + z B, noise)."""

    def __init__(self, x, y, k=16):
        self.offset = y.mean(0)
        _, s, v = np.linalg.svd(y - self.offset, full_matrices=False)
        self.basis = v[:k] * s[:k, None] / np.sqrt(len(y))
        z = self.encode(y)
        self.center = x.mean(0)
        self.beta = z.T @ (x - self.center) / len(z)
        self.noise = cov(x - self.center - z @ self.beta)

    def encode(self, y):
        return ((y - self.offset) @ self.basis.T) / (self.basis**2).sum(1)

    def decode(self, z):
        return self.offset + z @ self.basis

    def model(self, target=None, weight=0):
        m = self.center
        c = self.noise
        if weight:
            # Treat unlabelled variation as nuisance. Speed effects can be counted twice.
            m = (1 - weight) * m + weight * target.mean(0)
            c = (1 - weight) * c + weight * cov(target - target.mean(0))
        c = c + 0.05 * np.diag(c).mean() * np.eye(len(c))
        return Density(m, self.beta, c)


class Density:
    def __init__(self, m, b, c):
        self.m, self.b, self.c = m, b, c
        joint = c + b.T @ b
        self.obs = Gaussian(joint[:D, :D])
        self.full = Gaussian(joint)
        self.lik = Gaussian(c[:D, :D])
        self.speed = self.obs.precision @ b[:, :D].T
        self.rf = self.obs.precision @ joint[:D, D:]

    def score(self, x, truth=None):
        aligned = np.stack([pack(rotate(x, d)) for d in TAU], 1)
        u = aligned - self.m
        obs = u[:, :, :D]
        ll = self.obs.logp(obs)
        w = softmax(ll, axis=1)
        z = (w[:, :, None] * obs).sum(1) @ self.speed
        hidden = obs @ self.rf + self.m[D:]
        a, b = np.split(hidden, 2, axis=2)
        pred = rotate(
            (a + 1j * b).reshape(-1, 1, int(HIDDEN.sum()), 12), -np.tile(TAU, len(x))
        )
        pred = pred.reshape(len(x), len(TAU), -1)
        err = (w[:, :, None] * pred).sum(1) - x[:, HIDDEN].reshape(len(x), -1)
        nmse = (abs(err) ** 2).sum(1) / (abs(x[:, HIDDEN]) ** 2).sum((1, 2))
        nll = (logsumexp(ll, axis=1) - logsumexp(self.full.logp(u), axis=1)) / (
            hidden.shape[-1] // 2
        )
        scores = dict(nmse=nmse, nll=nll)
        if truth is not None:

            def evidence(v):
                return logsumexp(
                    self.lik.logp(obs - (v @ self.b[:, :D])[:, None]), axis=1
                )

            scores["logratio"] = evidence(truth) - evidence(np.roll(truth, 2, axis=0))
        return z, scores


class Gaussian:
    def __init__(self, c):
        L = np.linalg.cholesky(c)
        self.precision = np.linalg.inv(c)
        self.const = -np.log(np.diag(L)).sum() - 0.5 * len(c) * np.log(2 * np.pi)

    def logp(self, r):
        return self.const - 0.5 * ((r @ self.precision) * r).sum(-1)


def run(root):
    raw = generate(root, True)
    u = raw[1:, 1:] - raw[0, 0]
    y = fields().reshape(N, -1)
    rng = np.random.default_rng(650)

    def split(sl, k, seed):
        a = np.tile(u[sl].reshape(-1, 4, 8, 12), (k, 1, 1, 1))
        d = rng.uniform(-0.45, 0.45, len(a))
        x = noisy(a, d, rng.uniform(5, 30, len(a)), seed, True)
        return x, np.tile(np.repeat(y[sl], 2, 0), (k, 1)), d

    x, b, d = split(slice(0, TRAIN), 3, 651)
    split(slice(TRAIN, TEST), 1, 652)
    test, q, _ = split(slice(TEST, None), 1, 653)
    f = Forward(pack(rotate(x, d)), b)
    z, sim = f.model().score(test, f.encode(q))
    rms = lambda a: np.sqrt((a**2).mean(1))
    sim.update(
        prior=rms(f.offset - q),
        rmse=rms(f.decode(z) - q),
        projection=rms(f.decode(f.encode(q)) - q),
    )
    sim = {k: v.tolist() for k, v in sim.items()}
    for k, v in sim.items():
        print(k, np.mean(v[:64]), np.mean(v[64:]), flush=True)
    bank = {k: native(k) for k in PHANTOMS}
    data = {}
    for key, x in bank.items():
        target = pack(np.vstack([v for k, v in bank.items() if k != key]))
        data[key] = {}
        for a in (0.0, 0.5, 0.9, 1.0):
            model = f.model(target, a)
            pred, s = model.score(x)
            _, ablation = Density(model.m, np.zeros_like(model.b), model.c).score(x)
            s.update(null_nmse=ablation["nmse"], null_nll=ablation["nll"])
            s["offset"] = rms(f.decode(pred))
            data[key][str(a)] = {k: v.tolist() for k, v in s.items()}
            print(key, a, {k: round(v.mean(), 4) for k, v in s.items()}, flush=True)
        data[key]["ridge"] = reference(bank, key)
    (OUT / "speed_likelihood.json").write_text(
        json.dumps(dict(sim=sim, experimental=data), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (k, color) in enumerate(
        zip(["prior", "rmse", "projection"], ["#778aa5", "#007964", "#b97837"])
    ):
        ax[0].bar(
            np.arange(2) + 0.25 * (j - 1),
            np.mean(np.reshape(sim[k], (2, 64)), 1),
            0.25,
            label=["Prior", "Posterior", "Oracle projection"][j],
            color=color,
        )
    ax[0].set(
        xticks=[0, 1],
        xticklabels=["Single", "Double"],
        title="Simulated map RMSE (m/s)",
    )
    ax[0].legend(frameon=False, fontsize=8)
    for a, k, title in zip(
        ax[1:], ["nmse", "nll"], ["Masked RF NMSE", "NLL (nats / complex entry)"]
    ):
        for key, color in zip(bank, ["#778aa5", "#b97837", "#007964"]):
            w = [0.0, 0.5, 0.9, 1.0]
            a.plot(
                w,
                [np.mean(data[key][str(v)][k]) for v in w],
                "o-",
                label=key,
                color=color,
            )
        a.set(
            title=title,
            xlabel="Experimental covariance weight",
            xticks=[0, 0.25, 0.5, 0.75, 1],
        )
    ax[1].axhline(1, ls="--", color=".4")
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "speed_likelihood.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
