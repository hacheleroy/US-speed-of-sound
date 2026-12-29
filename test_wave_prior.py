import unittest
import numpy as np
from wave_prior import condition, measure, measurements, fit_kernel, smooth, C


class Reflectivity(unittest.TestCase):
    def test_gaussian_conditioning(self):
        g = np.random.default_rng(42)
        B = g.normal(size=(6, 12))
        for m in [0, 4, 12]:
            M = np.eye(12)[:m]
            cov, K = condition(B, M)
            np.testing.assert_allclose(K, B[:, :m], atol=1e-10)
            np.testing.assert_allclose(cov, B[:, m:] @ B[:, m:].T, atol=1e-10)

    def test_projection(self):
        m = measurements(7)
        np.testing.assert_allclose(m.sum(1), 1)
        self.assertTrue(np.all((m > 0).sum(0) == 1))
        v = np.random.default_rng(1).normal(size=(1, 43 * 73))
        q = smooth(v, 0.16, 1)
        np.testing.assert_allclose(m @ q.T, smooth(m, 0.16, 1) @ v.T, atol=1e-9)
        self.assertGreater(fit_kernel(q.reshape(1, 43, 73)), 0.1)

    def test_bits(self):
        r = measure(np.zeros((5, 5)), np.arange(5))
        np.testing.assert_allclose(r["bits"], 0, atol=1e-12)
        self.assertAlmostEqual(np.mean(r["mae"]), 24)
        r = measure(100 * np.eye(5), np.arange(5))
        np.testing.assert_allclose(r["bits"], np.log2(len(C)))
