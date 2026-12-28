import unittest
import numpy as np
from frequency_prior import adj, objective, fisher, conditional, TRAIN, TEST, covariance


class Spectra(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(16)
        self.cn = lambda *s: g.normal(size=s) + 1j * g.normal(size=s)
        m = self.cn(2, 96, 7) / 4
        self.gram = m @ adj(m)

    def test_gradient(self):
        x = np.linspace(-0.9, 0.4, 12)
        y = self.cn(2, 96, 1)
        S = y @ adj(y)
        f = lambda a: objective(a, self.gram, S)
        grad = np.array(
            [(f(x + z)[0] - f(x - z)[0]) / 2.0e-5 for z in np.eye(12) * 1.0e-5]
        )
        np.testing.assert_allclose(grad, f(x)[1], rtol=1.0e-6, atol=1.0e-7)

    def test_phase_fisher(self):
        K = self.gram[:1, :7, :7] + np.eye(7)
        J = self.cn(1, 7, 4).real
        J[:, :, 0] = 1
        H = fisher(K, J)
        P = np.linalg.inv(K[0])
        diffs = [-1j * (a[:, None] - a[None]) * K[0] for a in J[0].T]
        exact = [[np.trace(P @ u @ P @ v).real for u in diffs] for v in diffs]
        np.testing.assert_allclose(H, exact, atol=1.0e-11)
        np.testing.assert_allclose(H[0], 0, atol=1.0e-11)

    def test_controls(self):
        y = self.cn(2, 96)
        K = covariance(self.gram, np.zeros((3, 3)), np.ones(3))
        self.assertEqual(len(set(TRAIN) & set(TEST)), 0)
        q = conditional(K, y)
        self.assertAlmostEqual(q["nmse"], 1.0)
        self.assertAlmostEqual(q["gain"], 0.0)
