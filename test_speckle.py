import unittest
import numpy as np
from speckle_model import GRID, operator, conditional, replicated, scores


class Speckle(unittest.TestCase):
    def setUp(self):
        rx = np.column_stack([np.linspace(-0.007, 0.007, 9), np.zeros(9)])
        self.a = operator(
            rx[::3],
            rx,
            np.zeros(2),
            np.array([0.0, 1.0]),
            0.02,
            np.array([3e6, 4e6, 5e6]),
            0.06,
        )
        rng = np.random.default_rng(344)
        self.y = rng.normal(size=(3, 27)) + 1j * rng.normal(size=(3, 27))

    def test_single_channel_no_information(self):
        ll, _ = conditional(self.a, self.y[:, :1])
        self.assertLess(np.ptp(ll), 1e-10)

    def test_scale_and_no_leakage(self):
        ll, p = conditional(self.a, self.y[:, :16])
        other, q = conditional(self.a, (2 + 3j) * self.y[:, :16])
        np.testing.assert_allclose(ll - ll.max(), other - other.max(), atol=1e-9)
        np.testing.assert_allclose(p * (2 + 3j), q)
        a = scores(self.a, self.y, 16)
        self.y[:, 16:] *= 4
        b = scores(self.a, self.y, 16)
        self.assertEqual(a["mean"], b["mean"])
        self.assertNotEqual(a["nmse"], b["nmse"])

    def test_replica_matches_single(self):
        r = scores(self.a, self.y, 16)
        _, mu, e = replicated(self.a, self.y[..., None], 16)
        self.assertAlmostEqual(r["mean"], mu[0])
        self.assertAlmostEqual(r["nmse"], e[0])
