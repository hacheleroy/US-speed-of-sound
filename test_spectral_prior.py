import unittest
from spectral_prior import *


class Spectral(unittest.TestCase):
    def test_covariance(self):
        g = np.random.default_rng(16)
        a = cn(g, (3, 32, 12))
        K = covariance(a, TRUE)
        np.testing.assert_allclose(K, K.conj().T, atol=1.0e-10)
        self.assertGreater(np.linalg.eigvalsh(K).min(), -1.0e-9)
        np.testing.assert_allclose(covariance(a, np.eye(3))[:32, 32:], 0.0)

    def test_moments(self):
        g = np.random.default_rng(17)
        a = cn(g, (3, 32, 10))
        y = cn(g, (3, 32))
        u = moments(a, y)
        y.reshape(3, 8, 4)[:, :, 2:] *= 30
        np.testing.assert_allclose(moments(a, y), u)
        result = fit([np.stack([TRUE * u[1], u[1]])])
        np.testing.assert_allclose(result, TRUE, atol=1e-10)

    def test_gls(self):
        g = np.random.default_rng(87)
        d = cn(g, 96)
        B = cn(g, (96, 5))
        v = gls(np.eye(96), d, B)
        np.testing.assert_allclose(v.conj() @ B, 0, atol=1e-10)
        np.testing.assert_allclose(v.conj() @ d, 1, atol=1e-10)
