import unittest
import numpy as np
from discrepancy_design import empirical, loglike, log_z, PC, PG, adj, cn
from aperture_info import evidence


class Discrepancy(unittest.TestCase):
    def test_empirical(self):
        y = cn(np.random.default_rng(42), (2, 24, 3, 32))
        h = empirical(y)
        np.testing.assert_allclose(h, adj(h), atol=1.0e-12)
        np.testing.assert_allclose(np.trace(h, axis1=-2, axis2=-1), 32)
        self.assertGreater(np.linalg.eigvalsh(h).min(), 0.099)

    def test_endpoints(self):
        g = np.random.default_rng(531)
        a = cn(g, (3, 2, 3, 8, 9))
        y = cn(g, (8, 3, 8))
        k = a @ adj(a)
        h = np.eye(8)
        np.testing.assert_allclose(loglike(k, y, h, 0), evidence(k, y), atol=1.0e-9)
        v = loglike(k, y, h, 1)
        np.testing.assert_allclose(
            v, np.broadcast_to(-(abs(y) ** 2).sum((1, 2))[:, None, None, None], v.shape)
        )

    def test_normalization(self):
        self.assertAlmostEqual(log_z(np.zeros((len(PC), len(PG)))), 0.0)
