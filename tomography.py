"""Straight-ray travel-time experiments on a 32 mm square.

Distances are in mm, slowness perturbations in microseconds/m and delays in ns.
One mm times one microsecond/m equals one ns. No reflection data are used.
"""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import ndtri

N = 32
BASE = 1540.
S0 = 1e6 / BASE
NOISE = 10.
SIGMA = 10.
ELL = 2.5
SEED = 221226
DRAWS = 256
Z = ndtri(.975)
OUT = Path("results")
DESIGNS = {
    # Tx and Rx count per view, aperture fraction, orthogonal views
    "sparse": (8, 8, 1., 1),
    "narrow": (16, 16, .5, 1),
    "one_view": (16, 16, 1., 1),
    "two_views": (8, 16, 1., 2),
    "dense": (32, 32, 1., 1),
    "few_tx": (8, 32, 1., 1),
    "few_rx": (32, 8, 1., 1),
}


def trace(x0, x1, n=N):
    """Exact lengths in square pixels along the segment (x0,0) to (x1,n)."""
    if not (0 <= x0 < n and 0 <= x1 < n):
        raise ValueError("Both endpoints must be inside the aperture")
    # A vertical ray on an internal cell boundary samples both sides equally.
    if x0 == x1 and 0 < x0 < n and float(x0).is_integer():
        out = np.zeros((n, n))
        out[:, int(x0)-1:int(x0)+1] = .5
        return out
    edges = np.arange(n+1)
    cuts = edges / n
    if x0 != x1:
        cross = (edges-x0)/(x1-x0)
        cuts = np.unique(np.r_[cuts, cross[(cross > 0) & (cross < 1)]])
    middle = (cuts[1:]+cuts[:-1])/2
    ix = np.minimum((x0+(x1-x0)*middle).astype(int), n-1)
    iz = np.minimum((n*middle).astype(int), n-1)
    length = np.diff(cuts) * np.hypot(n, x1-x0)
    return np.bincount(iz*n+ix, weights=length, minlength=n*n).reshape(n,n)


def geometry(tx, rx, fraction, views, n=N):
    """Uniformly spaced element centers on opposing faces, then optional rotation."""
    if views not in (1, 2) or not 0 < fraction <= 1:
        raise ValueError("Invalid geometry")
    def points(k):
        return n/2 + n*fraction*((np.arange(k)+.5)/k - .5)
    rays = np.array([trace(a, b, n) for a in points(tx) for b in points(rx)])
    if views == 2:
        rays = np.concatenate((rays, rays.transpose(0, 2, 1)))
    return rays.reshape(-1, n*n)


def coords(n=N):
    z, x = np.indices((n, n)) + .5
    return x, z


def prior(n=N, sigma=SIGMA, ell=ELL):
    xy = np.stack(coords(n), axis=-1).reshape(-1, 2)
    distance = cdist(xy, xy)
    # Exponential spatial covariance, positive definite on distinct pixels.
    return sigma**2 * np.exp(-distance / ell)


def condition(A, K, noise=NOISE):
    """Return the gain and the full conditional covariance via a Cholesky solve."""
    cross = K @ A.T
    innovation = A @ cross + noise**2*np.eye(len(A))
    gain = cho_solve(cho_factor(innovation, lower=True), cross.T).T
    cov = K - gain @ cross.T
    return gain, (cov+cov.T)/2


def phantom():
    x, z = coords()
    speed = np.full((N,N), BASE)
    speed[((x-10)/5)**2+((z-12)/7)**2 < 1] = 1490
    speed[((x-23)/4)**2+((z-22)/5)**2 < 1] = 1590
    return speed


def speed(delta):
    return 1e6/(S0+delta)


def interval(mean, sd):
    """Inverse transform reverses ordering on positive slowness."""
    if np.min(S0+mean-Z*sd) <= 0:
        raise ValueError("Interval touches nonphysical slowness")
    return speed(mean+Z*sd), speed(mean-Z*sd)


def stats(v):
    return float(np.mean(v)), float(np.std(v, ddof=1)/np.sqrt(len(v)))


def contrast(C, K, x):
    # Positive weights on one half of the field and negative on the other.
    w = np.where(x.ravel() < N/2, 1., -1.) * (2/N**2)
    return float(np.sqrt((w @ C @ w)/(w @ K @ w)))


def main():
    OUT.mkdir(exist_ok=True)
    K = prior()
    truth = phantom().ravel()
    fixed = 1e6/truth-S0
    x, z = coords()
    samples = np.linalg.cholesky(K) @ np.random.default_rng(SEED).normal(size=(N*N, DRAWS))
    targets = np.column_stack((fixed, samples))
    rows = []
    maps = {"truth":truth.reshape(N,N).tolist()}
    for name, spec in DESIGNS.items():
        A = geometry(*spec)
        G, C = condition(A, K)
        sd = np.sqrt(np.diag(C))[:, None]
        # Common random numbers at equal ray counts, independent across fields.
        eps = np.random.default_rng(SEED+1).normal(size=(len(A), DRAWS+1))
        obs = A @ targets + NOISE*eps
        mean = G @ obs
        lo, hi = interval(mean, sd)
        hit = (speed(targets)>=lo) & (speed(targets)<=hi)
        rmse = np.sqrt(np.mean((speed(mean)-speed(targets))**2, axis=0))
        cov_avg, cov_se = stats(hit[:,1:].mean(axis=0))
        rmse_avg, rmse_se = stats(rmse[1:])
        coverage = A.sum(axis=0) > 0
        noise = np.random.default_rng(SEED+2).normal(size=(len(A), 128))
        repeats = speed(G @ ((A@fixed)[:, None]+NOISE*noise))
        repeat_rmse = np.sqrt(np.mean((repeats-truth[:,None])**2, axis=0))
        row = dict(phantom_mean_128=float(np.mean(repeat_rmse)),
                   phantom_sd_128=float(np.std(repeat_rmse, ddof=1)), design=name, tx=spec[0], rx=spec[1], aperture=spec[2],
                   views=spec[3], rays=len(A), illuminated=float(coverage.mean()),
                   matched_rmse=rmse_avg, matched_rmse_se=rmse_se,
                   coverage95=cov_avg, coverage95_se=cov_se,
                   width95=float((hi[:,1:]-lo[:,1:]).mean()),
                   phantom_rmse=float(rmse[0]), phantom_inclusion=float(hit[:,0].mean()),
                   sd_slowness=float(sd.mean()), effective_dof=float(np.trace(A @ G)),
                   lateral_sd_ratio=contrast(C, K, x), depth_sd_ratio=contrast(C, K, z))
        print(name, *(round(row[k], 4) for k in ("matched_rmse","coverage95","width95",
             "phantom_rmse","phantom_inclusion","lateral_sd_ratio","depth_sd_ratio")))
        rows.append(row)
        maps[name] = {k:v.reshape(N,N).round(8).tolist() for k,v in {
            "speed":speed(mean[:,0]), "sd":sd, "width":(hi-lo)[:,0],
            "length":A.sum(axis=0), "truth_in_interval":hit[:,0].astype(int)}.items()}
    with (OUT/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"maps.json").write_text(json.dumps(maps, separators=(",",":"))+"\n")
    (OUT/"settings.json").write_text(json.dumps(
        dict(n=N, pixel_mm=1, c0=BASE, noise_ns=NOISE, prior_sd_us_m=SIGMA,
             correlation_mm=ELL, seed=SEED, matched_fields=DRAWS,
             fixed_baseline_rmse=float(np.sqrt(np.mean((truth-BASE)**2)))), indent=2)+"\n")


if __name__ == "__main__":
    main()
