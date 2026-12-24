import unittest, tempfile
import numpy as np
from aperture.focus import direct, times, compile_kernel
from aperture.generate import mask, features, ANCHOR, BUDGET, calibrate
from aperture.active import choose
from aperture.data import ids
from aperture.study import metrics
from nvraw.data import ROWS


class MatrixTests(unittest.TestCase):
    def test_new(self):
        self.assertFalse(set(ids("test")) & set(ROWS))
        self.assertEqual(len(set(ids("test") + ids("cal") + ids("train"))), 40)

    def test_focus(self):
        iq = np.zeros((180, 1024, 180), np.complex64)
        rng = np.random.default_rng(42)
        for tx in [30, 110]:
            iq[tx] = rng.normal(size=iq[tx].shape) + 1j * rng.normal(size=iq[tx].shape)
        t = times()[772:773]
        out = np.zeros((1, 5, 180), "complex64")
        with tempfile.TemporaryDirectory() as d:
            compile_kernel(d)(1, iq, -0.17, t, out)
        ref = direct(iq, -0.17, t[0])
        self.assertLess(np.linalg.norm(out[0] - ref) / np.linalg.norm(ref), 0.001)

    def test_masks(self):
        for n in BUDGET:
            tx = mask(n)
            self.assertEqual(len(set(tx)), n)
            self.assertTrue(set(ANCHOR) <= set(tx))
        r = np.ones((1, 32, 32, 5, 180), "complex64")
        base = features(r, ANCHOR, np.array([1510.0]))
        r[..., np.setdiff1d(np.arange(180), ANCHOR)] = np.nan
        self.assertTrue(np.array_equal(base, features(r, ANCHOR, np.array([1510.0]))))

    def test_policy(self):
        d = np.random.default_rng(29).normal(size=(32, 32, 32))
        tx, score = choose(d)
        self.assertEqual(len(set(tx)), 12)
        self.assertTrue(set(ANCHOR) <= set(tx))
        np.testing.assert_array_equal(tx, choose(d + 1520)[0])
        self.assertGreater(score, 0)

    def test_spectral_partition(self):
        y = np.random.default_rng(29).normal(size=(5, 32, 32))
        y -= y.mean((1, 2), keepdims=True)
        v = metrics(y, 0 * y)
        self.assertAlmostEqual(np.linalg.norm(v["band_contributions"]), v["rmse"])
