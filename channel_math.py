"""Physical delay interpolation for masked real receive traces."""

import numpy as np
from native_math import SPEED


def masks(n):
    # Two observed, two inner validation, two observed, two outer test.
    i = np.arange(n)
    return i[i % 4 < 2], i[i % 8 // 2 == 1], i[i % 8 // 2 == 3]


def cubic(traces, q):
    j = np.floor(q).astype(int)
    if j.min() < 1 or j.max() + 2 >= traces.shape[-1]:
        raise ValueError("RF time outside record")
    t = q - j
    a, b, c, d = [np.take_along_axis(traces, j + k, axis=-1) for k in (-1, 0, 1, 2)]
    return b + 0.5 * t * (
        (c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (3 * (b - c) + d - a))
    )


def predict(support, dr, fs, times, vel=SPEED):
    # support: event x target x neighbour x time. Evaluate every speed
    # against identical target RF indices. Only observed traces enter here.
    delay = fs * dr[None] / vel[:, None, None, None]
    q = times[None, :, :, None, :] + delay[..., None]
    return cubic(support[None], q).mean(3)


def neighbors(rx, center, depth, fold):
    train, val, test = masks(len(rx))
    target = (val, test)[fold]
    mask = (target >= 2) & (target + 2 < len(rx))
    mask &= np.linalg.norm(rx[target] - center, axis=1) < 0.46 * depth
    target = target[mask]
    if not len(target):
        raise ValueError("empty receiver fold")
    ix = np.argsort(abs(target[:, None] - train), axis=1)[:, :4]
    return target, train[ix]


def loss_table(data, rx, center, pts, depth, send, fs, fold):
    target, near = neighbors(rx, center, depth, fold)
    # Each event has a designated focal point. send includes initial-time bias.
    r = np.linalg.norm(pts[:, None] - rx[target], axis=-1)
    dr = np.linalg.norm(pts[:, None, None] - rx[near], axis=-1) - r[:, :, None]
    mid = np.rint((send[:, None] + r / 1540) * fs).astype(int)
    t = np.arange(-round(1.2e-6 * fs), round(1.2e-6 * fs) + 1)
    times = mid[:, :, None] + t
    y = np.take_along_axis(data[:, target], times, axis=-1)
    support = data[:, near]
    norm = np.sum(y**2, dtype=float)
    if norm <= 0:
        raise ValueError("empty traces")

    def error(v):
        pred = predict(support, dr, fs, times, v)
        return np.sum((pred - y) ** 2, axis=(1, 2, 3)) / norm

    return np.r_[
        error(np.array([np.inf])),
        np.concatenate([error(s) for s in np.array_split(SPEED, 8)]),
    ]


def wave_errors(data, rx, center, pts, depth, send, fs, angle, vel=SPEED):
    # Diffuse field on a fan about the probe normal. Independent frequency
    # bins with a white receiver noise floor of 0.1 times signal power.
    support, valid, test = masks(len(rx))
    radius = np.linalg.norm(rx - center, axis=1)

    def crop(i):
        return i[radius[i] < depth * 0.46]

    src = crop(support)
    va, te = crop(valid), crop(test)
    ids = np.r_[src, va, te]
    assert min(len(src), len(va), len(te)) > 0
    # Identical RF windows for all sensors within each transmit event.
    mid = np.rint((send + depth / 1540) * fs).astype(int)
    half = round(1.2e-6 * fs)
    q = mid[:, None] + np.arange(-half, half + 1)
    assert q.min() >= 0 and q.max() < data.shape[-1]
    clip = np.take_along_axis(data[:, ids], q[:, None], axis=2)
    Y = np.fft.rfft(clip, axis=-1).transpose(2, 1, 0)
    freqs = np.fft.rfftfreq(clip.shape[-1], 1 / fs)
    # Parseval for an odd number of samples.
    Y[1:] *= np.sqrt(2)
    normal = (pts[0] - center) / depth
    tangent = np.array([normal[1], -normal[0]])
    sn = np.linspace(-1, 1, 49) * np.sin(np.deg2rad(angle))
    unit = sn[:, None] * tangent + np.sqrt(1 - sn[:, None] ** 2) * normal
    length = (rx[ids] - center) @ unit.T
    n = len(src)
    out = []
    for speeds in np.array_split(vel, min(12, len(vel))):
        k = 2j * np.pi * freqs[None, :] / speeds[:, None]
        A = np.exp(k[:, :, None, None] * length) / np.sqrt(len(sn))
        K = A @ A[:, :, :n].conj().swapaxes(-1, -2)
        coeff = np.linalg.solve(K[:, :, :n, :] + 0.1 * np.eye(n), Y[None, :, :n, :])
        pred = K[:, :, n:, :] @ coeff
        residual = abs(pred - Y[None, :, n:]) ** 2
        out.append(
            [
                residual[:, :, sl].sum((1, 2, 3)) / np.sum(abs(Y[:, n:][:, sl]) ** 2)
                for sl in (slice(0, len(va)), slice(len(va), None))
            ]
        )
    return np.concatenate(out, axis=1)


def regression_stats(data, rx, center, pts, depth, send, fs, fold):
    target, near = neighbors(rx, center, depth, fold)
    r = np.linalg.norm(pts[:, None] - rx[target], axis=-1)
    mid = np.rint((send[:, None] + r / 1540) * fs).astype(int)
    half = round(1.2e-6 * fs)
    times = mid[:, :, None] + np.arange(-half, half + 1)
    lag = round(0.25e-6 * fs)
    q = times[:, :, :, None] + np.arange(-lag, lag + 1)
    assert q.min() >= 0 and q.max() < data.shape[-1]
    y = np.take_along_axis(data[:, target], times, axis=-1)
    neighbours = data[:, np.sort(near, axis=1)]
    x = np.take_along_axis(neighbours[:, :, None, :, :], q[:, :, :, None, :], axis=-1)
    x = x.reshape(y.size, -1)
    # Separate the two within-gap positions. Same array order on both folds.
    stats = []
    for j in [0, 1]:
        mask = np.broadcast_to(target[None, :, None] % 2 == j, y.shape).ravel()
        z = np.column_stack([x[mask], y.ravel()[mask]]).astype(float)
        stats.append(z.T @ z / np.sum(y.astype(float) ** 2))
    return np.array(stats)


def regression(stats):
    inner, outer = stats.mean(0)
    A = inner[:, :-1, :-1]
    lam = 0.01 * A.trace(axis1=1, axis2=2) / A.shape[1]
    coef = np.linalg.solve(
        A + lam[:, None, None] * np.eye(A.shape[1]), inner[:, :-1, -1:]
    )
    v = np.column_stack([coef[:, :, 0], -np.ones(2)])
    return float(np.einsum("bi,bij,bj->", v, outer, v))
