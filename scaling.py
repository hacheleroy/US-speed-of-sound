"""Conditional sampling on one fixed transmission geometry. Run from repository root."""
import json
from pathlib import Path
from time import perf_counter
from resource import getrusage, RUSAGE_SELF

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, softmax
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from tomography import geometry

OUT = Path('results/scaling')
DIMS = [3, 6, 10, 16]
SEEDS = [103, 104, 105, 106, 107]
TEST, DRAWS, STEPS, BATCH = 128, 128, 480, 256
SCALE = 2.5


def design(d):
    a = geometry(16, 16, 1., 1, n=32)
    c = np.cos(np.pi*(np.arange(32)+.5)[:, None]*np.arange(1, d+1)/32)
    assert np.max(abs(a@np.repeat(c, 32, axis=0))) < 1e-10
    r = a@np.tile(c, (32, 1))
    r *= .8/np.linalg.norm(r, axis=0)
    assert np.linalg.matrix_rank(r) == d
    return r


def interaction(r):
    # p(s|y) is proportional to exp(s.h + s.J.s/2), h=R^T y.
    j = -(r.T@r)
    np.fill_diagonal(j, 0)
    k = np.arange(len(j)-1)
    j[k, k+1] += .4
    j[k+1, k] += .4
    return j


def simulate(r, n, seed):
    rng = np.random.default_rng(seed)
    d = r.shape[1]
    p = np.full(d, 1/(1+np.exp(-.8)))
    p[0] = .5
    s = np.cumprod(np.where(rng.random((n, d)) < p, 1., -1.), 1)
    # Generate the sufficient statistic directly, with projected noise covariance.
    g = r.T@r
    h = s@g + rng.normal(size=s.shape)@np.linalg.cholesky(g).T
    return tuple(torch.tensor(x, dtype=torch.float32) for x in
                 (h, s, SCALE*s+rng.normal(size=s.shape)))


def exact(h, j):
    d = len(j)
    signs = 2.*((np.arange(2**d)[:, None] >> np.arange(d)) & 1)-1
    logits = h@signs.T + .5*((signs@j)*signs).sum(1)
    return signs, softmax(logits, axis=1)


def mlp(width, out):
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, out))


class RealNVP(nn.Module):
    """Conditional affine couplings. Forward maps standard noise to contrasts."""
    def __init__(self, d):
        super().__init__()
        self.layers = nn.ModuleList(mlp(2*d, 2*d) for _ in range(4))
        self.register_buffer('mask', (torch.arange(d) % 2).float())

    def forward(self, h, x, inverse=False):
        ld = x.new_zeros(len(x))
        for i in (range(3, -1, -1) if inverse else range(4)):
            m = self.mask if i % 2 else 1-self.mask
            a, b = self.layers[i](torch.cat((h, m*x), 1)).chunk(2, 1)
            a, b = a.tanh()*(1-m), b*(1-m)
            x = (x-b)*(-a).exp() if inverse else x*a.exp()+b
            ld = ld-a.sum(1) if inverse else ld+a.sum(1)
        return x, ld

    def nll(self, h, z):
        x, ld = self(h, z, inverse=True)
        return .5*(x.square()+np.log(2*np.pi)).sum(1)-ld


def train(kind, d, data, seed, steps=STEPS):
    torch.manual_seed(seed)
    model = RealNVP(d) if kind == 'NVP' else mlp(2*d+(kind == 'Flow'), d)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(8500+d)
    for k in range(steps):
        h, s, z = [x[k*BATCH:(k+1)*BATCH] for x in data]
        t = torch.rand(len(h), 1, generator=rng)
        if kind == 'NVP':
            loss = model.nll(h, z).mean()/d
        elif kind == 'Hybrid':
            # Independent uniform reveal clocks. Learn only the yet masked signs.
            mask = torch.rand(s.shape, generator=rng) >= t
            logits = 2*h+model(torch.cat((h, s.masked_fill(mask, 0)), 1))
            loss = F.binary_cross_entropy_with_logits(logits[mask], (1+s[mask])/2)
        else:
            eps = torch.randn(s.shape, generator=rng)
            x = (1-t)*eps+t*z
            loss = F.mse_loss(model(torch.cat((h, x, t), 1)), z-eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def guided(h, j, x, steps=16):
    # x_theta = sin(theta) z + cos(theta) eps. Conditional component variance is one.
    # Four damped mean-field iterations approximate E[s | x_theta, y].
    for k in range(steps):
        angle = k*np.pi/(2*steps)
        field = h+SCALE*np.sin(angle)*x
        mean = torch.tanh(field)
        for _ in range(4):
            mean = .5*(mean+torch.tanh(field+mean@j))
        velocity = SCALE*np.cos(angle)*mean
        delta = np.pi/(2*steps)
        x = np.cos(delta)*x+np.sin(delta)*velocity
    return x


@torch.no_grad()
def draw(kind, model, h, j, eps, seed):
    d = h.shape[1]
    noise = eps.reshape(-1, d)
    cond = h.repeat_interleave(eps.shape[1], 0)
    if kind == 'NVP':
        x = model(cond, noise)[0]
    elif kind == 'Hybrid':
        rng = torch.Generator().manual_seed(seed)
        order = torch.rand(noise.shape, generator=rng).argsort(1)
        u = torch.rand(noise.shape, generator=rng)
        s = torch.zeros_like(noise)
        for idx in order.split(1, dim=1):
            logits = 2*cond+model(torch.cat((cond, s), 1))
            positive = (u < logits.sigmoid()).float().gather(1, idx)
            s.scatter_(1, idx, 2*positive-1)
        # Exact constant-velocity transport conditional on the completed signs.
        x = noise+SCALE*s
    elif kind == 'Flow':
        x = noise
        for k in range(8):
            t = torch.full((len(x), 1), k/8)
            mid = x+model(torch.cat((cond, x, t), 1))/16
            x = x+model(torch.cat((cond, mid, t+1/16), 1))/8
    elif kind == 'Guided':
        x = guided(cond, j, noise)
    else:
        raise ValueError(kind)
    return x.reshape(eps.shape).numpy()


def score(x, ref, pos):
    n, m, d = x.shape
    def kernel(a, b):
        return np.exp(-cdist(a, b, 'sqeuclidean')/(2*d*SCALE**2))
    def within(a):
        return (kernel(a, a).sum()-m)/(m*(m-1))
    mmd = [within(a)+within(b)-2*kernel(a, b).mean() for a, b in zip(x, ref)]
    return np.column_stack((mmd, np.mean(abs((x > 0).mean(1)-pos), axis=1),
                            (abs(x) < 1).mean((1, 2))))


def run(d):
    r = design(d)
    j = interaction(r)
    h, _, truth = simulate(r, TEST, 20000+d)
    signs, p = exact(h.numpy(), j)
    pos = p@ndtr(SCALE*signs)
    mu = SCALE*p@signs
    second = (p@((signs[:, :, None]*signs[:, None, :]).reshape(len(signs), -1)))
    cov = np.eye(d)+SCALE**2*second.reshape(-1, d, d)-mu[:, :, None]*mu[:, None, :]
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(9000+d)
    ref = SCALE*signs[np.array([rng.choice(len(signs), DRAWS, p=w) for w in p])]
    ref += rng.normal(size=ref.shape)
    data = simulate(r, STEPS*BATCH, 30000+d)
    results = {}
    for kind in ['Gaussian', 'NVP', 'Flow', 'Hybrid', 'Guided']:
        scores, costs, params, nll = [], [], 0, []
        for seed in SEEDS:
            eps = torch.randn(TEST, DRAWS, d, generator=torch.Generator().manual_seed(seed+500))
            model = None
            if kind in ('Flow', 'Hybrid', 'NVP'):
                model = train(kind, d, data, seed)
                params = sum(x.numel() for x in model.parameters())
                if kind == 'NVP':
                    nll.append(model.nll(h, truth).mean().item()/d)
            jt = torch.tensor(j, dtype=torch.float32)
            start = perf_counter()
            x = (mu[:, None]+eps.numpy()@chol.transpose(0, 2, 1) if kind == 'Gaussian'
                 else draw(kind, model, h, jt, eps, seed))
            costs.append(1e3*(perf_counter()-start)/TEST)
            scores.append(score(x, ref, pos))
        v = np.stack(scores)
        boot = np.random.default_rng(873).integers(TEST, size=(1000, TEST))
        results[kind] = dict(metrics=v.mean((0, 1)).tolist(), per_seed=v.mean(1).tolist(),
                             ci95=np.quantile(v.mean(0)[boot].mean(1), [.025, .975], axis=0).tolist(),
                             ms=float(np.median(costs)), parameters=params, nll_per_dim=nll)
        print(d, kind, results[kind]['metrics'], results[kind]['ms'], flush=True)
    return results


def plot(results):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.65), layout='constrained')
    for ax, k, title in zip(axes, [0, 1, 2], ['Joint MMD² × 1000', 'Sign probability MAE', 'Mass between modes (%)']):
        for name, color in zip(results[str(DIMS[0])], ['#697885', '#b57603', '#925990', '#147761', '#2464ab']):
            vals = [results[str(d)][name] for d in DIMS]
            scale = [1000, 1, 100][k]
            y = np.array([v['metrics'][k] for v in vals])*scale
            lo, hi = np.array([v['ci95'] for v in vals]).transpose(1, 0, 2)[:, :, k]*scale
            ax.plot(DIMS, y, 'o-', color=color, label=name, markersize=4)
            ax.fill_between(DIMS, lo, hi, color=color, alpha=.12)
        ax.set(title=title, xlabel='Hidden contrasts', xticks=DIMS)
        ax.grid(axis='y', alpha=.2)
    axes[-1].axhline(100*(ndtr(1-SCALE)-ndtr(-1-SCALE)), color='black', ls=':', label='Exact gap')
    fig.legend(*axes[-1].get_legend_handles_labels(), loc='outside lower center', ncol=6, fontsize=9)
    fig.savefig(OUT/'scaling.png', dpi=140)


if __name__ == '__main__':
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    res = {}
    for dim in DIMS:
        res[str(dim)] = run(dim)
        (OUT/'metrics.json').write_text(json.dumps(dict(results=res, seeds=SEEDS, test=TEST,
            draws=DRAWS, steps=STEPS, batch=BATCH, torch=str(torch.__version__),
            metrics=['mmd2', 'sign_mae', 'gap'], peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss),
            indent=2, allow_nan=False)+'\n')
    plot(res)
