import unittest
import numpy as np
from residual_screen import phase, fit, evaluate, audit


class ScreenTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(782)
        self.p = rng.normal(size=(8, 3, 32)) + 1j * rng.normal(size=(8, 3, 32))
        self.f = np.tile([2e6, 3e6, 4.2e6], (8, 1))
        self.x = rng.uniform(-1, 1, (8, 32))

    def test_delay_and_slope(self):
        y = self.p * 0.65 * phase(self.f, self.x, 45, -30)
        params = fit(self.p, y, self.f, self.x)
        np.testing.assert_allclose(params[4], [0.65, 45, -30])
        self.assertLess(evaluate(self.p, y, self.f, self.x, params)[:, 4].max(), 1e-16)

    def test_no_leakage(self):
        y = self.p * 0.28 * phase(self.f, self.x, -15, 0)
        a = audit(self.p, y, self.f, self.x)
        y[:, :, :16] *= 3j
        b = audit(self.p, y, self.f, self.x)
        self.assertEqual(a["parameters"], b["parameters"])
        self.assertEqual(a["inner"], b["inner"])
        self.assertNotEqual(a["outer"], b["outer"])
        np.testing.assert_allclose(a["parameters"][3], [0.28, -15, 0])

    def test_zero(self):
        q = np.zeros_like(self.p)
        r = audit(q, self.p, self.f, self.x)
        np.testing.assert_allclose(r["outer"], 1)

    def test_inversion(self):
        r = audit(self.p, -0.6 * self.p, self.f, self.x)
        self.assertAlmostEqual(r["parameters"][5][0], -0.6)
        self.assertAlmostEqual(r["outer"][5], 0.0)
