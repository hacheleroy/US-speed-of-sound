import unittest
import numpy as np
from phase_information import (
    GRID,
    C,
    phase,
    edges,
    tile,
    information,
    gain,
    estimate,
    scan,
    TREES,
)
from scipy.special import i1e, i0e


class PhaseTest(unittest.TestCase):
    def setUp(self):
        self.t = dict(
            freq=np.array([3, 4, 5]) * 1e6,
            rx=np.c_[np.linspace(-0.006, 0.005, 8), np.zeros(8)],
            depth=0.012,
            center=np.zeros(2),
            normal=np.array([0.0, 1.0]),
        )
        self.t["y"] = np.exp(
            -1j * phase(self.t, np.array([C]))[0, ..., None]
        ) * np.ones(4)

    def test_invariance(self):
        for tree in TREES.values():
            r = tile(self.t, tree)
            q = tile(dict(self.t, y=self.t["y"] * np.exp(1j * np.arange(4))), tree)
            np.testing.assert_allclose(q["u"], r["u"], atol=1e-10)
            v = scan([q], np.zeros((3, 7)), np.ones((3, 7)))
            self.assertEqual(v["native"], C)
            self.assertEqual(v["shifts"], [-40, 0, 40])
            self.assertAlmostEqual(v["chosen"], v["nominal"])

    def test_circular(self):
        angle = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
        z = np.exp(1j * angle)
        for k in [0.0, 0.01, 0.5, 4.0]:
            p = np.exp(gain(z, 0.15, k))
            self.assertAlmostEqual(p.mean(), 1.0)
            grad = -k * np.sin(angle - 0.15)
            self.assertAlmostEqual(np.mean(p * grad**2), k * i1e(k) / i0e(k))
        mu, k = estimate(z.reshape(-1, 1, 1))
        self.assertAlmostEqual(k.item(), 0.0)

    def test_nuisance(self):
        r = tile(self.t, TREES["Wide"])
        k = np.ones_like(r["g"])
        a, b = information(k, r["g"], r["b"])
        self.assertTrue(a >= b > 0)
        # A free delay per edge fits the entire speed direction.
        np.testing.assert_allclose(
            r["g"] / self.t["freq"][:, None],
            np.broadcast_to(r["g"][0] / self.t["freq"][0], r["g"].shape),
            rtol=1e-6,
            atol=1e-15,
        )
        self.assertAlmostEqual(information(k, r["g"], r["g"])[1], 0.0)

    def test_distinct_holdout(self):
        r = tile(self.t, TREES["Adjacent"])
        k = np.ones((3, 7))
        r["u"][..., 2:] *= -1
        v = scan([r], k * 0, k)
        self.assertEqual(v["native"], C)
        self.assertLess(v["chosen"], 0)
