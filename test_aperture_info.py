import unittest
import numpy as np
from aperture_info import (
    masks,
    PC,
    PG,
    information,
    posterior,
    evidence,
    marginal,
    cn,
    adj,
)
from joint_reference import likelihood


class Aperture(unittest.TestCase):
    def test_equal_counts(self):
        ix = list(masks().values())
        self.assertEqual(len(set(map(tuple, ix))), 24)
        for i in ix:
            self.assertEqual(len(set(i)), 8)
            self.assertEqual(len(set(i % 4)), 2)
            self.assertEqual(len(set(i // 4)), 4)

    def test_likelihood(self):
        g = np.random.default_rng(42)
        A = cn(g, (3, 2, 3, 8, 7))
        y = cn(g, (9, 3, 8))
        np.testing.assert_allclose(
            evidence(A @ adj(A), y), likelihood(A, y), atol=1.0e-9
        )

    def test_integrate(self):
        u = np.zeros((4, len(PC), len(PG), 3))
        p = posterior(marginal(u))
        np.testing.assert_allclose(p, np.broadcast_to(PC, p.shape))
        np.testing.assert_allclose(information(p), 0.0, atol=1.0e-12)
        u[:, 0, :, 2] = 10.0
        self.assertTrue(np.all(information(posterior(marginal(u))) > 0))

    def test_shared_geometry(self):
        g = np.random.default_rng(123)
        log = g.normal(size=(2, len(PC), len(PG), 3))
        p = posterior(marginal(log).sum(0))
        v = np.exp(log).mean(-1).prod(0) @ PG * PC
        np.testing.assert_allclose(p, v / v.sum())
