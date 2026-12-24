"""P1 and P2. Fit to map contrasts, score whole phantoms."""

from pathlib import Path
import json, sys, hashlib
import numpy as np, torch
from torch import nn
from nvraw.point import Correction, inputs
from nvraw.metrics import describe, paired
from nvraw.data import TX
from .data import ROWS, ids

OUT = Path("results/aperture")
BUDGET = [6, 12, 30, 60, 90, 180]


def save(name, v):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def data(folder, split):
    rows = [dict(np.load(folder / f"r-{k}.npz")) for k in ids(split)]
    return tuple(np.stack([r[key] for r in rows]) for key in ("r", "y"))


def centered(y):
    return y - y.mean((-1, -2), keepdims=True)


def spread(n):
    return np.floor((np.arange(n) + 0.5) * 180 / n).astype(int)


def representation(r, kind="focus", tx=None):
    if tx is not None:
        r = np.take(r, tx, axis=-1)
    if kind == "distortion":
        # Backpropagation to the input point removes the transmit phase screen
        # predicted in the homogeneous model. Keep six complex subapertures.
        q = r[..., 2, :].reshape(*r.shape[:3], 6, -1)
        a = q.mean(-1)
        scale = (abs(q) ** 2).mean(-1) ** 0.5
    else:
        if kind == "diagonal":
            r = r[..., 2:3, :]
        a = r.mean(-1)
        scale = (abs(r) ** 2).mean(-1) ** 0.5
    h = a / (scale + 1e-8)
    log = np.log(abs(a) + 1.0e-7)
    log = (log - log.mean((1, 2), keepdims=True)) / 2
    x = np.concatenate([log, h.real, h.imag, abs(h)], -1)
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).float()


def pad(x):
    return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 24 - x.shape[1]))


def phase(folder, split):
    rows = [dict(np.load(folder / f"phase-wide-{k}.npz")) for k in ids(split)]
    return inputs({k: np.stack([r[k] for r in rows]) for k in rows[0]})


def blocks(folder, split, idx):
    g = np.stack([np.load(folder / f"raw{k}.npz")["g"][idx] for k in ids(split)])
    return torch.from_numpy(g).flatten(-2)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Correction(24)
        self.filters = nn.Parameter(torch.randn(6, 8, 2))

    def forward(self, x):
        if x.is_complex():
            w = torch.view_as_complex(self.filters)
            w = w / w.norm(dim=1, keepdim=True)
            powers = (x @ (w.conj()[:, :, None] * w[:, None, :]).flatten(1).T).real
            p = torch.log(powers.clamp_min(1.0e-10))
            mask = (x[..., 0].real > 0).unsqueeze(-1)
            avg = (mask * p).sum((2, 3), keepdim=True) / mask.sum(
                (2, 3), keepdim=True
            ).clamp_min(1)
            x = (mask * (p - avg) / 3).permute(0, 1, 4, 2, 3).flatten(1, 2)
        pred = self.net(pad(x))[:, 0]
        return (pred - pred.mean((1, 2), keepdim=True)) * 10


def fit(x, y):
    models = []
    for seed in [117, 118, 119]:
        torch.manual_seed(seed)
        m = Net()
        opt = torch.optim.AdamW(m.parameters(), lr=0.002)
        gen = torch.Generator().manual_seed(seed)
        for epoch in range(40):
            if epoch == 30:
                opt.param_groups[0]["lr"] = 0.0006
            for idx in torch.randperm(len(x), generator=gen).split(8):
                loss = ((m(x[idx]) - torch.tensor(y[idx])) / 10).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        models.append(m.eval())
    return models


@torch.no_grad()
def predict(models, x):
    return torch.stack([m(x) for m in models]).mean(0).numpy()


def metrics(y, p):
    row = describe(y, p)
    f = np.fft.fftfreq(32) * 32
    radius = np.hypot(f[:, None], f)
    err = abs(np.fft.fft2(y - p, norm="ortho")) ** 2
    row["band_contributions"] = [
        float(np.sqrt((err * ((radius > lo) & (radius <= hi))).mean()))
        for lo, hi in [(0, 3), (3, 8), (8, 24)]
    ]
    row["rms_contrast"] = float(np.sqrt((p**2).mean()))
    row["across_case_r"] = (
        float(np.corrcoef((y - y.mean(0)).ravel(), (p - p.mean(0)).ravel())[0, 1])
        if np.max(np.ptp(p, axis=0)) > 0
        else None
    )
    return row


def audit(folder):
    fields = [dict(np.load(folder / f"r-{k}.npz")) for k in ROWS]
    assert len({hashlib.sha256(a["y"].tobytes()).digest() for a in fields}) == len(ROWS)
    save(
        "focus",
        dict(
            max_relative_error=float(max(a["check"] for a in fields)),
            median_reciprocity=float(np.median([a["rec"] for a in fields])),
            offsets_mm=[-0.6, -0.3, 0, 0.3, 0.6],
            unique=len(fields),
        ),
    )


def run(folder):
    torch.set_num_threads(2)
    a, ya = data(folder, "train")
    b, y = data(folder, "test")
    ya, y = centered(ya), centered(y)
    pred = {"flat": y * 0, "template": np.broadcast_to(ya.mean(0), y.shape)}
    for kind in ["iq", "phase", "focus", "distortion"]:
        if kind == "iq":
            x, t = [blocks(folder, s, 0) for s in ["train", "test"]]
        elif kind == "phase":
            x, t = [phase(folder, s) for s in ["train", "test"]]
        else:
            x, t = representation(a, kind), representation(b, kind)
        models = fit(x, ya)
        pred[kind] = predict(models, t)
        if kind == "focus":
            focus = models
        print(kind, describe(y, pred[kind])["rmse"])
        del x, t
    scores = {k: metrics(y, v) for k, v in pred.items()}
    save(
        "representations",
        dict(
            scores=scores,
            reference_contrast=float(np.sqrt((y**2).mean())),
            paired={k: paired(scores[k], scores["template"]) for k in scores},
        ),
    )
    # P2. Hold the full-aperture model fixed for the interventions and budget sweep.
    rng = np.random.default_rng(108)
    pred["permuted"] = np.roll(pred["focus"], 1, 0)
    pred["phase_scrambled"] = predict(
        focus,
        representation(
            b
            * np.exp(2j * np.pi * rng.random((len(b), 1, 1, 1, 180))).astype(
                "complex64"
            )
        ),
    )
    pred["diagonal"] = predict(
        fit(representation(a, "diagonal"), ya), representation(b, "diagonal")
    )
    for n in BUDGET:
        pred["tx" + str(n)] = predict(focus, representation(b, tx=spread(n)))
    checks = {k: metrics(y, v) for k, v in pred.items() if k not in scores}
    save(
        "controls",
        dict(
            scores=checks,
            paired_vs_full={k: paired(v, scores["focus"]) for k, v in checks.items()},
        ),
    )
    np.savez(folder / "maps.npz", y=y, **pred)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
