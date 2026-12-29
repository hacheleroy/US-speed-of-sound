import unittest
import numpy as np
from timing_robustness import factors, stress, fit, TEST


class Timing(unittest.TestCase):
    def test_recovery(self):
        i, j = np.triu_indices(12, 1)
        rng = np.random.default_rng(42)
        p = rng.normal(size=(2, 12)) * np.array([[0.12], [3.0]])
        p -= p.mean(1, keepdims=True)
        for tag, param in [
            ("Both", p),
            ("Phase", p * [[1], [0]]),
            ("Delay", p * [[0], [1]]),
        ]:
            cross = factors(param, i, j)
            cross[:, TEST] = 2j
            np.testing.assert_allclose(fit(i, j, cross, tag), param, atol=1.0e-9)

    def test_gauge(self):
        i, j = np.triu_indices(10, 1)
        p = np.random.default_rng(705).normal(size=(2, 10))
        np.testing.assert_allclose(factors(p, i, j), factors(p + [[0.6], [10]], i, j))

    def test_score_efficiency(self):
        rng = np.random.default_rng(70)
        x = rng.normal(size=(18, 20))
        c = x @ x.T + np.eye(len(x))
        j = rng.normal(size=(6, 18))
        t = rng.normal(size=(2, 18, 18))
        d = t + t.transpose(0, 2, 1)
        np.testing.assert_allclose(stress(c, j, d, 0)["efficiency"], 1.0, atol=1.0e-10)
        for k in ["retained", "efficiency"]:
            v = stress(c, j, d, 0.25)[k]
            self.assertGreater(min(v), 0)
            self.assertLessEqual(max(v), 1 + 1e-10)
