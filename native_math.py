"""Radial travel times and a coherence-based generalized update."""

import numpy as np
from scipy.special import softmax

SPEED = np.arange(1380.0, 1661.0, 5.0)
DEPTH = np.arange(12, 37, 8) * 0.001


def path(v):
    thickness = np.diff(np.r_[0, DEPTH])
    return DEPTH[:, None] / np.cumsum(thickness[:, None] / v, axis=-2)


def layers(c):
    return np.diff(np.r_[0, DEPTH])[:, None] / np.diff(
        np.vstack((np.zeros((1, 6)), DEPTH[:, None] / c)), axis=0
    )


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def infer(curves, draws, beta):
    # Generalized Bayes update. One standardized focus score per tile.
    z = (curves - curves.mean(-1, keepdims=True)) / curves.std(-1, keepdims=True).clip(
        min=1e-8
    )
    q = path(draws)
    score = sum(np.interp(a, SPEED, b) for a, b in zip(q.reshape(len(q), -1).T, z))
    valid = (q.min((1, 2)) >= SPEED.min()) & (q.max((1, 2)) <= SPEED.max())
    w = softmax(np.where(valid, beta * score, -np.inf))
    return (
        np.einsum("n,nij->ij", w, q),
        np.einsum("n,nij->ij", w, draws),
        float(1 / (w @ w)),
    )
