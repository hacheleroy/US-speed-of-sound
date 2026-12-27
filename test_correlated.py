import unittest
import numpy as np
from correlated import decay, support, operator, adj, posterior, infer
from speckle_model import scores


class Correlated(unittest.TestCase):
    def setUp(self):
        self.rx = np.column_stack([np.linspace(-0.004, 0.004, 12), np.zeros(12)])
        self.freq = np.array([3e6, 4e6, 5e6])
        self.A = operator(
            self.rx[::3],
            self.rx,
            np.zeros(2),
            np.array([0.0, 1.0]),
            0.02,
            self.freq,
            0.06,
        )
        rng = np.random.default_rng(1285)
        self.y = rng.normal(size=(3, 48, 1)) + 1j * rng.normal(size=(3, 48, 1))
        self.base = self.A @ adj(self.A)
        self.K = (self.A @ support(0.02, 0.06) @ adj(self.A)) * decay(
            self.rx, self.freq, 4
        )

    def test_limit(self):
        np.testing.assert_allclose(decay(self.rx, self.freq, 4, 0), 1)
        ref = scores(self.A, self.y[..., 0], 32)
        lp, mu, err, w = posterior([infer(self.base, self.y)], self.y)
        self.assertAlmostEqual(ref["mean"], mu[0])
        self.assertAlmostEqual(ref["nmse"], err[0])

    def test_psd(self):
        self.assertGreater(np.linalg.eigvalsh(self.K).min(), -1e-8)
        d = decay(self.rx, self.freq, 4)
        np.testing.assert_allclose(d[:, :4, :4], 1)
        self.assertTrue((d[:, 0, -1] < 1).all())

    def test_no_leakage(self):
        def calc(y):
            return posterior([infer(K, y) for K in (self.base, self.K)], y)

        p, m, e, w = calc(self.y)
        self.y[:, 32:] *= 2j
        q, a, b, c = calc(self.y)
        np.testing.assert_allclose(p, q)
        np.testing.assert_allclose(w, c)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertNotAlmostEqual(e[0], b[0])

    def test_shared_scale(self):
        def calc(y):
            return posterior([infer(K, y) for K in (self.base, self.K)], y)

        _, m, e, w = calc(self.y)
        _, a, b, c = calc((2 + 4j) * self.y)
        np.testing.assert_allclose(w, c)
        np.testing.assert_allclose(m, a)
        np.testing.assert_allclose(e, b)
