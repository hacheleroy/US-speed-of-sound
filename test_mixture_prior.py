import unittest
import numpy as np
from mixture_prior import boundaries, summary, compare, maps, observe, op, likelihood


class Mixture(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(27)

    def test_contrasts(self):
        for curved in (False, True):
            x = boundaries(self.g, 96, curved)
            self.assertEqual(x.shape, (96, 6))
            np.testing.assert_allclose(x.sum(1), 0, atol=1e-12)

    def test_no_information(self):
        v = maps(self.g, 20)
        x, ess, m = summary(np.zeros((1, len(v))), v)
        np.testing.assert_allclose(x[0], v.mean(0))
        np.testing.assert_allclose(ess, 20)
        np.testing.assert_allclose(m, 0.5)

    def test_likelihood_shift(self):
        ll = self.g.normal(size=(4, 12))
        v = maps(self.g, 12)
        for a, b in zip(summary(ll, v), summary(ll + 5000, v)):
            np.testing.assert_allclose(a, b, atol=1e-9)

    def test_equal_budget(self):
        y = observe(self.g, maps(self.g, 3))
        v = maps(self.g, 128)
        s = self.g.integers(-1, 2, 128)
        edges = boundaries(self.g, len(v))
        rows = compare(y, (v, s), edges)
        v[64:] = edges[64:]
        expected = summary(likelihood(op(v, s), y), v)
        for a, b in zip(rows["Mixture"], expected):
            np.testing.assert_allclose(a, b, atol=1e-9)
