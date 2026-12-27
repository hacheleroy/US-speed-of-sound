import unittest
import numpy as np
from cross_band import forecast, synthetic, assess


class BandTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(138)
        shape = (12, 3, 8, 4, 9)
        self.a = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(18)
        self.f = np.array([4.0, 5.0, 6.0]) * 1e6
        self.y, self.truth = synthetic(self.a, self.f, 122)

    def test_gauge(self):
        rho, h, t = self.truth
        c = 0.65 + 0.24j
        shift = 34.0
        compensated = h * np.exp(2j * np.pi * self.f * shift * 1e-9) / c
        np.testing.assert_allclose(
            forecast(self.a, (rho * c, compensated, t + shift), self.f, "Delay"),
            forecast(self.a, self.truth, self.f, "Delay"),
            atol=1e-12,
        )

    def test_separation(self):
        r = assess(self.a, self.y, self.f, self.truth)
        self.assertLess(r["Delay"]["test"], r["Response"]["test"])
        self.assertLess(r["Delay"]["delay_rmse"], 6.0)
        self.assertEqual(r["Delay"]["spectrum"][1], [1, 0])

    def test_split(self):
        before = assess(self.a, self.y, self.f)
        self.y[:, :, :, 2:] *= -2
        after = assess(self.a, self.y, self.f)
        for k in before:
            self.assertEqual(before[k]["train"], after[k]["train"])
            self.assertEqual(before[k]["spectrum"], after[k]["spectrum"])
            self.assertNotEqual(before[k]["test"], after[k]["test"])
