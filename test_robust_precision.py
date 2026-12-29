import unittest
import numpy as np
from robust_precision import moments, efficiency, optimize, change
from timing_robustness import stress


class Robust(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(42)
        self.w = r.normal(size=(2, 10))
        self.j = r.normal(size=(6, 20))
        x = r.normal(size=(20, 28))
        self.c = x @ x.T + np.eye(20)
        self.alt = 0.65 * self.c + 0.35 * np.eye(20) * np.trace(self.c) / 20
        self.bank = np.linalg.inv([self.c, self.alt])
        self.env = [moments(self.bank, self.j, self.w, u) for u in [self.c, self.alt]]

    def test_matched(self):
        for i, s in enumerate(self.env):
            np.testing.assert_allclose(efficiency(np.eye(2)[i], s), 1, atol=1.0e-10)

    def test_previous_sandwich(self):
        prev = stress(self.c, self.j, change(self.c, self.w), 0.35)
        np.testing.assert_allclose(
            efficiency([1.0, 0.0], self.env[1]), prev["efficiency"], atol=1.0e-10
        )

    def test_mixture(self):
        w = np.array([0.2, 0.8])
        direct = moments(
            (w[0] * self.bank[0] + w[1] * self.bank[1])[None], self.j, self.w, self.alt
        )
        np.testing.assert_allclose(
            efficiency(w, self.env[1]), efficiency([1.0], direct), atol=1.0e-10
        )

    def test_fit(self):
        w = optimize(self.env)
        self.assertAlmostEqual(sum(w), 1)
        self.assertGreaterEqual(min(w), 0)

        def worst(x):
            return min(efficiency(x, s).mean() for s in self.env)

        self.assertGreaterEqual(worst(w) + 1.0e-7, max(worst(x) for x in np.eye(2)))
