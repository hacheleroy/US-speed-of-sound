import unittest
import numpy as np
from tempered_maps import decode, temper, op, collapse, likelihood, summaries


class Tempering(unittest.TestCase):
    def test_center(self):
        z = np.random.default_rng(21).normal(size=(80, 10))
        np.testing.assert_allclose(decode(z).sum(1), 0, atol=1e-10)
        np.testing.assert_allclose(decode(z), decode(np.roll(z, 5, 1)))

    def test_constant(self):
        np.testing.assert_allclose(decode(np.zeros((3, 10))), 0)

    def test_likelihood(self):
        g = np.random.default_rng(777)
        v = decode(g.normal(size=(11, 10)))
        a = op(v, g.integers(-1, 2, len(v)))
        y = g.normal(size=24) + 1j * g.normal(size=24)
        l = collapse(a, y)[0]
        r = likelihood(a, y[None])[0]
        np.testing.assert_allclose(l - l[0], r - r[0], atol=1e-8)

    def test_sampling(self):
        y = np.ones(24, complex)
        (v, p, q), k, r = temper(y, 33, n=24)
        self.assertAlmostEqual(v.sum(), 0)
        self.assertAlmostEqual(p.sum(), 1)
        self.assertAlmostEqual(q.sum(), 1)
        self.assertTrue(1 <= k <= 24)
        self.assertTrue(np.all((r >= 0) & (r <= 1)))

    def test_summary(self):
        v = np.eye(6)
        _, p, q = summaries(v, np.arange(6) % 3 - 1, np.ones(6) / 6)
        np.testing.assert_allclose(q, 1 / 3)
        np.testing.assert_allclose(p, 1 / 6)
