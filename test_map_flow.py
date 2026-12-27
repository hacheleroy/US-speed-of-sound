import unittest
import numpy as np
import torch
from map_flow import H, train, generate, posterior, maps, boundaries


class MapFlow(unittest.TestCase):
    def test_helmert(self):
        np.testing.assert_allclose(H.T @ H, np.eye(6) - 1 / 6, atol=1e-12)

    def test_training_and_generation(self):
        g = np.random.default_rng(14)
        v = np.vstack([maps(g, 40), boundaries(g, 40)])
        z = g.normal(size=(96, 5))
        x = generate(train(v, steps=4), z, 4)
        self.assertEqual(x.shape, (96, 6))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x.sum(1), 0, atol=1e-10)
        np.testing.assert_allclose(x, generate(train(v, steps=4), z, 4))

    def test_power_zero(self):
        v = np.arange(60).reshape(10, 6)
        y, ess = posterior(np.arange(20).reshape(2, 10), v, 0)
        np.testing.assert_allclose(y[0], v.mean(0))
        np.testing.assert_allclose(ess, 10)

    def test_concentration(self):
        ll = np.arange(32)[None, :]
        v = ll.T
        a, e = posterior(ll, v, 0.5)
        b, f = posterior(ll, v, 1.0)
        self.assertLess(float(f[0]), float(e[0]))
        self.assertGreater(float(b[0, 0]), float(a[0, 0]))
