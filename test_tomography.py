import unittest

import numpy as np

from tomography import condition, geometry, interval, prior, speed, trace


class TomographyTests(unittest.TestCase):
    def test_lengths_and_symmetry(self):
        for a,b in [(1., 1.), (.5, .5), (1.7, 7.4), (.5, 7.5)]:
            p = trace(a,b,8)
            self.assertAlmostEqual(p.sum(), np.hypot(8, b-a))
            np.testing.assert_allclose(p, trace(b,a,8)[::-1], atol=1e-12)
            np.testing.assert_allclose(p, trace(8-a,8-b,8)[:,::-1], atol=1e-12)
            self.assertTrue(np.all(p>=0))

    def test_exact_precision_formula(self):
        A = geometry(3, 5, 1, 2, n=6)
        K = prior(6)
        gain, cov = condition(A,K,noise=4.)
        precision = np.linalg.inv(K) + A.T@A/16.
        np.testing.assert_allclose(precision @ cov, np.eye(36), atol=1e-11)
        np.testing.assert_allclose(precision @ gain, A.T/16, atol=1e-11)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0.)
        self.assertLessEqual(np.max(np.diag(cov)-np.diag(K)), 1e-10)

    def test_add_views(self):
        K = prior(8)
        A = geometry(4,4,1,1,n=8)
        B = geometry(4,4,1,2,n=8)
        np.testing.assert_allclose(B[:len(A)], A)
        _, c1 = condition(A,K)
        _, c2 = condition(B,K)
        self.assertGreaterEqual(np.linalg.eigvalsh(c1-c2).min(), -1e-9)
        self.assertLess(np.trace(c2), np.trace(c1))

    def test_order_of_speed_bounds(self):
        lo, hi = interval(0., 10.)
        self.assertLess(lo, speed(0.))
        self.assertGreater(hi, speed(0.))
        self.assertAlmostEqual(speed(0.), 1540.)

    def test_horizontal_layers(self):
        # A depth profile with zero sum has vanishing straight-ray integrals
        # along every ray connecting the top and bottom faces.
        layer = np.repeat([-1.,1.], 32)
        A = geometry(6,6,1,1,n=8)
        B = geometry(6,6,1,2,n=8)
        np.testing.assert_allclose(A@layer, 0, atol=1e-12)
        self.assertGreater(np.linalg.norm(B@layer), 0.)
