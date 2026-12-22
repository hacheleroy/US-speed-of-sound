import unittest

import numpy as np
from scipy.stats import multivariate_normal

from conditional_flow import exact_cdf, exact_quantiles, integrate, reconstruct, setup, simulate
from tomography import NOISE


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = setup()

    def test_scalar_reduction(self):
        a, k, m, l, gain, c, axis, contrast, d = self.model
        s = a@k@a.T + NOISE**2*np.eye(len(a))
        self.assertAlmostEqual(l@s@l, 4.)
        self.assertAlmostEqual(l@a@m, 2.)
        self.assertAlmostEqual(contrast@c@contrast, 1.)
        np.testing.assert_allclose(c@contrast, axis, atol=1e-10)
        np.testing.assert_allclose(m-gain@a@m, axis*d, atol=1e-10)
        y = np.arange(len(a))*.1
        ll = [multivariate_normal.logpdf(y, sign*(a@m), s) for sign in [1, -1]]
        self.assertAlmostEqual(l@y, ll[0]-ll[1])

    def test_completion_and_cdf(self):
        _, _, base, _ = simulate(self.model, 1, 11)
        vals = np.array([-2., 3.])
        x = reconstruct(self.model, base[0], vals, np.random.default_rng(13))
        np.testing.assert_allclose((x-base)@self.model[-2], vals, atol=1e-10)
        u = np.linspace(.01, .99, 30)
        w = np.array([[.2], [.8]])
        cdf = exact_cdf(exact_quantiles(u, w, 3.), w, 3.)
        np.testing.assert_allclose(cdf, np.broadcast_to(u, cdf.shape), atol=1e-11)

    def test_midpoint_time_and_condition(self):
        class Field:
            def predict(self, x):
                return (x[:, 1]+1)/2+3*x[:, 2]
        actual = integrate(Field(), np.array([1., -1.]), np.array([0., 1.]), 4)
        np.testing.assert_allclose(actual, [[1.5, 2.5], [-.5, .5]])
