import unittest
import numpy as np
from shared_screen import efficiency, geometry, TREES, tile, native


class SharedTest(unittest.TestCase):
    def setUp(self):
        order = TREES["Adjacent"]
        self.items = []
        for z in [0.012, 0.020, 0.028, 0.036]:
            for x in np.linspace(-0.005, 0.005, 6):
                t = dict(
                    rx=np.c_[np.linspace(-0.01, 0.01, 8), np.zeros(8)],
                    depth=z,
                    normal=np.array([0.0, 1.0]),
                    center=np.array([x, 0.0]),
                    freq=1e6 * np.arange(4, 7),
                    y=np.ones((3, 8, 4), complex),
                )
                self.items.append(dict(**tile(t, order), rx=t["rx"], freq=t["freq"]))
        self.A, self.D, self.B, self.L = geometry(self.items, order)

    def test_gauge(self):
        np.testing.assert_allclose(self.D @ np.ones(8), 0.0, atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(np.c_[self.A, self.D]), 31)
        self.assertEqual(np.linalg.matrix_rank(np.c_[self.A, self.D @ self.B]), 28)

    def test_project(self):
        w = np.ones(len(self.A))
        self.assertEqual(efficiency(self.A, self.L, w)["rank"], 0)
        full = efficiency(self.A, self.D, w)
        self.assertEqual(full["rank"], 24)
        self.assertLessEqual(
            full["mean"], efficiency(self.A, self.D @ self.B, w)["mean"]
        )

    def test_holdout(self):
        mask = np.arange(len(self.A)) // 21 % 2 == 0
        mu = np.zeros(len(mask))
        k = np.full_like(mu, 0.2)
        r = native(self.items, self.A, self.D @ self.B, mu, k, mask)
        for t in self.items[1::2]:
            t["u"] *= -1
        q = native(self.items, self.A, self.D @ self.B, mu, k, mask)
        np.testing.assert_allclose(q["Joint"]["coeff"], r["Joint"]["coeff"])
        self.assertNotEqual(q["Joint"]["test"], r["Joint"]["test"])
