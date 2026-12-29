import unittest
import numpy as np
from unknown_response import Expert, measure, draws, moments, real


class TestMixture(unittest.TestCase):
    def test_covariance_and_evidence(self):
        g = np.random.default_rng(67)
        x = g.normal(size=(12, 5))
        y = g.normal(size=(12, 4))
        e = Expert(x, y)
        mu, ll = e.infer(x)
        cov = np.cov(np.hstack([x, y]).T)
        c = cov[:5, :5] + e.var * np.eye(5)
        cross = cov[:5, 5:]
        np.testing.assert_allclose(mu, e.y + (x - e.x) @ np.linalg.solve(c, cross))
        np.testing.assert_allclose(
            e.root.T @ e.root, cov[5:, 5:] - cross.T @ np.linalg.solve(c, cross)
        )
        np.testing.assert_allclose(
            -2 * ll,
            np.linalg.slogdet(c)[1]
            + ((x - e.x) * np.linalg.solve(c, (x - e.x).T).T).sum(1),
        )

    def test_clean(self):
        x = np.ones((5, 4, 8, 12), complex)
        np.testing.assert_allclose(real(x), measure(x, 0, np.inf, 4))

    def test_draws(self):
        g = np.random.default_rng(62)
        net = Expert(g.normal(size=(12, 5)), g.normal(size=(12, 4)))
        mu = np.array([[[-1.0] * 4, [1.0] * 4]])
        w = np.array([[0.25, 0.75]])
        m, s = moments(mu, w, [net, net])
        z = draws([net, net], mu, w, 10000, 61)
        np.testing.assert_allclose(z.mean(0), m, atol=0.04)
        np.testing.assert_allclose(z.std(0), s, atol=0.04)
