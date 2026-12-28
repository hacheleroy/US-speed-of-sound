import unittest
import numpy as np
from complex_screen import conditional, objective, A, B, score


class Likelihood(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(42)
        self.y = g.normal(size=(2, 3, 32)) + 1j * g.normal(size=(2, 3, 32))
        self.J = g.normal(size=(2, 3, 32, 6)) * 0.02
        self.K = np.eye(32) + 0.01 * self.y[..., None] * self.y[..., None, :].conj()
        self.cov = conditional(self.K)

    def test_derivative(self):
        b = np.arange(6) * 0.1
        args = (self.y[..., A], self.cov[0], self.J[..., A, :])
        f = lambda t: objective(t, *args)[0]
        d = 1e-5
        grad = [(f(b + v * d) - f(b - v * d)) / (2 * d) for v in np.eye(6)]
        np.testing.assert_allclose(objective(b, *args)[1], grad, atol=1.0e-7)

    def test_conditional(self):
        p, w, s = self.cov
        self.assertTrue((np.linalg.eigvalsh(s) > 0).all())
        log = lambda a: np.linalg.slogdet(a)[1]
        np.testing.assert_allclose(log(self.K), log(s) - log(p), atol=1e-10)

    def test_no_leakage(self):
        u = score(self.y, self.J, self.cov, "Joint")
        self.y[..., B] *= 2j
        v = score(self.y, self.J, self.cov, "Joint")
        self.assertEqual(u["speed"], v["speed"])
        self.assertEqual(u["screen"], v["screen"])
        self.assertNotEqual(u["gain"], v["gain"])

    def test_white(self):
        white = conditional(np.broadcast_to(np.eye(32), self.K.shape))
        r = score(self.y, self.J, white, "Joint")
        np.testing.assert_allclose(r["gain"], 0)
        np.testing.assert_allclose(r["nmse"], 1)
