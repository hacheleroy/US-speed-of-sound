"""Local single-scattering model in SI units, with unknown complex reflectivity."""

import numpy as np
from scipy.special import softmax
from native_math import SPEED

GRID = SPEED[::2]
NOISE = 0.25


def operator(tx, rx, center, normal, depth, freq, width, speeds=GRID, angles=None):
    """Scatterers follow the nominal central time. Shape speed, bin, pair, scatterer."""
    unit = np.array([normal[1], -normal[0]])
    lateral = np.linspace(-1, 1, 41) * width * depth
    q = (
        center
        + normal * depth * (speeds[:, None, None] / 1540)
        + lateral[None, :, None] * unit
    )
    receive = (
        np.linalg.norm(rx[None, :, None] - q[:, None], axis=-1) / speeds[:, None, None]
    )
    if angles is None:
        send = (
            np.linalg.norm(tx[None, :, None] - q[:, None], axis=-1)
            / speeds[:, None, None]
        )
    else:
        # Programmed tangential slowness remains fixed in seconds per metre.
        p = np.sin(angles) / 1540
        send = q[:, None, :, 0] * p[None, :, None] + q[:, None, :, 1] * np.sqrt(
            speeds[:, None, None] ** -2 - p[None, :, None] ** 2
        )
    delay = (receive[:, :, None, :] + send[:, None, :, :]).reshape(
        len(speeds), -1, len(lateral)
    )
    return np.exp(-2j * np.pi * freq[None, :, None, None] * delay[:, None]) / np.sqrt(
        len(lateral)
    )


def adj(a):
    return a.conj().swapaxes(-1, -2)


def conditional(A, y, noise=NOISE):
    # Proper complex normal per frequency. Integrate unknown shared power within
    # each bin with p(scale) proportional to 1/scale. Drop constants in speed.
    n = y.shape[-1]
    a = A[:, :, :n]
    K = a @ adj(a) + noise * np.eye(n)
    coef = np.linalg.solve(K, y[None, :, :, None])
    power = (y[None, :, :, None].conj() * coef).sum((-2, -1)).real
    logp = -np.linalg.slogdet(K)[1] - n * np.log(power.clip(min=1e-30) / n)
    pred = (A[:, :, n:] @ adj(a) @ coef)[..., 0]
    return logp.sum(1), pred


def scores(A, y, n, grid=GRID):
    ll, pred = conditional(A, y[:, :n])
    probs = softmax(ll)
    held = y[:, n:]

    def err(v):
        return float(np.sum(abs(v - held) ** 2) / np.sum(abs(held) ** 2))

    return dict(
        loglik=ll - ll.max(),
        mean=probs @ grid,
        mode=grid[ll.argmax()],
        nmse=err(np.einsum("s,sft->ft", probs, pred)),
        fixed=err(pred[grid == 1540][0]),
        edge=float(ll.argmax() in (0, len(grid) - 1)),
    )


def replicated(A, y, n):
    """One inverse per grid candidate and all synthetic replicates."""
    a = A[:, :, :n]
    K = a @ adj(a) + NOISE * np.eye(n)
    coef = np.linalg.solve(K, y[None, :, :n])
    power = (y[None, :, :n].conj() * coef).sum(-2).real
    ld = np.linalg.slogdet(K)[1][..., None]
    fixed = (-ld - power).sum(1)
    unknown = (-ld - n * np.log(power / n)).sum(1)
    p = softmax(unknown, axis=0)
    pred = np.einsum("sj,sfhj->fhj", p, A[:, :, n:] @ adj(a) @ coef)
    nmse = np.sum(abs(pred - y[:, n:]) ** 2, (0, 1)) / np.sum(
        abs(y[:, n:]) ** 2, (0, 1)
    )
    return GRID @ softmax(fixed, 0), GRID @ p, nmse


def matched(make, seed, n=32, repeats=32):
    """New continuous speeds and off-grid echoes in the same array geometry."""
    rng = np.random.default_rng(seed)

    def cn(size):
        return (rng.normal(size=size) + 1j * rng.normal(size=size)) / np.sqrt(2)

    speeds = rng.uniform(1400, 1640, repeats)
    B = make(0.06, speeds)
    rho = cn((B.shape[1], B.shape[-1], repeats))
    clean = np.einsum("jfnr,frj->fnj", B, rho)
    y = clean + np.sqrt(NOISE) * cn(clean.shape)
    A = make(0.06, GRID)
    oracle = -np.sum(abs(A[:, :, :n] @ rho - y[None, :, :n]) ** 2, (1, 2)) / NOISE
    fixed, unknown, err = replicated(A, y, n)
    _, wide, bad = replicated(make(0.24, GRID), y, n)
    return np.stack([speeds, GRID @ softmax(oracle, 0), fixed, unknown, wide, err, bad])
