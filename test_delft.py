import unittest
import numpy as np

from delft import delays, diffusion, operator, posterior


class PhantomTests(unittest.TestCase):
    def test_signed_lag(self):
        x = np.random.default_rng(42).normal(size=(1, 100))
        lag, rho = delays(np.roll(x, 1, axis=1), x)
        np.testing.assert_allclose(lag, [500.0], atol=0.01)
        np.testing.assert_allclose(rho, [1.0])

    def test_chord(self):
        p = np.array([[-300.0, 0.0]])
        q = np.array([[100.0, 0.0]])
        a = operator(p, q)[0]
        np.testing.assert_allclose(a.sum(), 72.0)
        np.testing.assert_allclose(a, operator(q, p)[0])

    def test_posterior(self):
        basis, m, v = posterior(np.array([[1.0]]), np.array([3.0]), np.array([[2.0]]), 1.0)
        np.testing.assert_allclose(basis @ m, [2.4])
        np.testing.assert_allclose((basis**2) @ v, [0.8])
        x = diffusion(m, v, np.random.default_rng(123), draws=10000) @ basis.T
        self.assertAlmostEqual(x.mean(), 2.4, delta=0.035)
        self.assertAlmostEqual(x.var(), 0.8, delta=0.065)
