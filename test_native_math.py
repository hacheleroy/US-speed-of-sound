import unittest
import numpy as np
from native_math import path, layers, infer, SPEED, DEPTH


class Radial(unittest.TestCase):
    def test_roundtrip(self):
        v = np.random.default_rng(77).uniform(1400, 1600, (4, 6))
        np.testing.assert_allclose(layers(path(v)), v)
        np.testing.assert_allclose(path(np.full_like(v, 1520)), 1520)

    def test_path_units(self):
        v = np.ones((4, 6)) * 1600
        v[0] = 1400
        self.assertAlmostEqual(path(v)[1, 0], 0.02 / (0.012 / 1400 + 0.008 / 1600))

    def test_prior_only_and_focus(self):
        q = np.array([1440.0, 1500.0, 1560.0])[:, None, None] * np.ones((3, 4, 6))
        z = np.tile(-((SPEED - 1440) ** 2), (24, 1))
        a, b, ess = infer(z, q, 0)
        np.testing.assert_allclose(a, 1500)
        np.testing.assert_allclose(b, 1500)
        self.assertAlmostEqual(ess, 3)
        a, b, ess = infer(z, q, 1)
        self.assertLess(a.mean(), 1490)
        self.assertLess(ess, 3)
