import unittest
import numpy as np
from speed_likelihood import Forward, Gaussian, pack, HIDDEN, cov
from scipy.stats import multivariate_normal


class Likelihood(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(92)
        self.x = r.normal(size=(28, 4, 8, 12)) + 1j * r.normal(size=(28, 4, 8, 12))
        self.f = Forward(pack(self.x), r.normal(size=(28, 8)), 5)

    def test_decomposition(self):
        f = self.f
        np.testing.assert_allclose(
            f.noise + f.beta.T @ f.beta, cov(pack(self.x) - f.center), atol=1e-10
        )

    def test_logp(self):
        c = np.array([[3.0, 0.5], [0.5, 2.0]])
        x = np.array([[1.0, 0.2], [0.0, -0.3]])
        np.testing.assert_allclose(
            Gaussian(c).logp(x), multivariate_normal(cov=c).logpdf(x)
        )

    def test_no_hidden_leak(self):
        m = self.f.model(pack(self.x[:4]), 0.5)
        x = self.x[-3:].copy()
        z, s = m.score(x)
        x[:, HIDDEN] *= 5j
        z2, s2 = m.score(x)
        np.testing.assert_allclose(z, z2)
        self.assertFalse(np.allclose(s["nll"], s2["nll"]))
