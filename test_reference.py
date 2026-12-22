import unittest
from math import sqrt
from reference import condition, contrast_sd


class TravelTimeTests(unittest.TestCase):
    def test_unobserved_contrast(self):
        mean, cov = condition([(0.01, 0.01)], [1e-7])
        self.assertAlmostEqual(contrast_sd(cov) * 1e6, sqrt(200))
        self.assertAlmostEqual(mean[0] * 1e6, 1000 / 201)
        self.assertEqual(mean[0], mean[1])

    def test_geometry_and_order(self):
        rows = [(0.01, 0.01), (0.015, 0.005)]
        data = [1e-7, 0.5e-7]
        m, cov = condition(rows, data)
        reverse, _ = condition(rows[::-1], data[::-1])
        self.assertLess(contrast_sd(cov) * 1e6, 3.0)
        for a, b in zip(m, reverse):
            self.assertAlmostEqual(a * 1e6, b * 1e6)

    def test_repeated_path(self):
        _, cov = condition([(0.01, 0.01)] * 2, [0.0, 0.0])
        self.assertAlmostEqual(contrast_sd(cov) * 1e6, sqrt(200))
