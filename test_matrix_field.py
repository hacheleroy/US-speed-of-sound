import unittest
import numpy as np
from matrix_field import (
    modes,
    covariance,
    sample,
    forecast,
    adj,
    TRAIN,
    TEST,
    BLOCK,
    cn,
)


class Fields(unittest.TestCase):
    def test_moments(self):
        g = np.random.default_rng(4)
        Y = cn(g, (3, 4, 96))
        f = g.normal(size=(4, 3))
        V = modes(Y, f, False)
        S = covariance(V, 4, 96, 0.1)
        z = Y.reshape(-1, 96)
        np.testing.assert_allclose(
            S[0], 0.9 * np.eye(96) + 0.1 * z.T @ z.conj() / 12, atol=1e-11
        )
        K = covariance(modes(Y, f, True), 4, 4, 0.5)
        self.assertTrue(
            (np.linalg.matrix_rank(K - 0.5 * np.eye(96), tol=1e-9) <= 4).all()
        )
        self.assertGreater(np.linalg.eigvalsh(K * BLOCK).min(), 0.4999)

    def test_condition(self):
        rng = np.random.default_rng(7)
        U = cn(rng, (1, 96, 5))
        K = covariance(U, 1, 5, 0.3)
        x = cn(rng, (1, len(TRAIN)))
        mu, S = forecast(K, x)
        P = np.linalg.inv(K[0])
        np.testing.assert_allclose(
            np.linalg.inv(S[0]), P[np.ix_(TEST, TEST)], atol=1e-12
        )
        np.testing.assert_allclose(
            mu[0], -S[0] @ P[np.ix_(TEST, TRAIN)] @ x[0], atol=1e-12
        )
        residual = sample(mu, S, rng, 5000)[:, 0, :3] - mu[0, :3]
        np.testing.assert_allclose(
            residual.T @ residual.conj() / len(residual), S[0, :3, :3], atol=0.05
        )
