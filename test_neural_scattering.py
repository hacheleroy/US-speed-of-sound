import unittest
import numpy as np
from neural_scattering import neural, posterior, predict, SHAPE


class Prior(unittest.TestCase):
    def test_adjoint(self):
        r = np.random.default_rng(38)
        k = r.normal(size=(5, 5))
        s = r.random(SHAPE)
        a, b = r.normal(size=(2, 2, np.prod(SHAPE)))
        self.assertAlmostEqual(
            float(np.sum(neural(a, s, k) * b)),
            float(np.sum(a * neural(b, s, k, True))),
            places=8,
        )

    def test_integral(self):
        r = np.random.default_rng(20)
        B = r.normal(size=(4, 9))
        y = r.normal(size=(7, 4))
        ll, m = posterior(B, y)
        V = np.linalg.inv(np.eye(9) + B.T @ B)
        a = y @ B @ V
        np.testing.assert_allclose(a, m)
        np.testing.assert_allclose(
            ll,
            0.5
            * (
                np.linalg.slogdet(V)[1]
                - np.sum((y - a @ B.T) ** 2, 1)
                - np.sum(a * a, 1)
            ),
        )

    def test_uniform(self):
        G = np.ones((5, 2, 3))
        p, m = predict(G, np.ones((6, 2)), lambda a, adj: a)
        np.testing.assert_allclose(p, 0.2)
        np.testing.assert_allclose(m, 2 / 7)
