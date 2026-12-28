import unittest
import numpy as np
from tx_response import fit, phase, fold, DELAY, GAIN


class Transfer(unittest.TestCase):
    def setUp(self):
        self.f = np.array([4.0, 5.0, 6.0]) * 1e6
        g = np.random.default_rng(42)
        self.x = g.normal(size=(6, 3, 8, 2)) + 1j * g.normal(size=(6, 3, 8, 2))
        self.y = self.x * (GAIN * phase(self.f, DELAY))[:, None, :]

    def test_exact(self):
        h, p = fit(self.x, self.y, self.f)
        self.assertEqual(p["ns"], DELAY.tolist())
        np.testing.assert_allclose(p["gain"], GAIN)
        for k in ["GainDelay", "Band"]:
            np.testing.assert_allclose(h[k][:, None, :] * self.x, self.y)

    def test_held_file(self):
        data = {
            k: (self.f, dict(Native=(self.x, self.x, self.y))) for k in ["A", "B", "C"]
        }
        a = fold(data, "C", "Native")
        data["C"] = (self.f, dict(Native=(self.x, self.x, -self.y)))
        b = fold(data, "C", "Native")
        self.assertEqual(a["calibration"], b["calibration"])
        self.assertAlmostEqual(a["metrics"]["GainDelay"]["nmse"], 0)
        self.assertAlmostEqual(b["metrics"]["GainDelay"]["nmse"], 4)
