import unittest
import numpy as np
from local_lens import lenses, continuous, combine, metrics


class LocalLens(unittest.TestCase):
    def test_reflection(self):
        x = np.linspace(-4, 4, 91)
        a = lenses(x, x * 0 + 2.55)
        np.testing.assert_allclose(a[0], 0)
        np.testing.assert_allclose(a[1], a[2, ::-1])
        np.testing.assert_allclose(a[1], -a[3])

    def test_continuous(self):
        x = np.random.default_rng(42).normal(size=(12, 43, 73))
        a = continuous(x, order=4)
        self.assertTrue((a > 0).all())
        np.testing.assert_allclose(a.sum(1), (x * x).sum() / len(x))
        np.testing.assert_allclose(continuous(x, order=3), a[:8])
        self.assertGreater(a.std(0).mean(), 0)

    def test_identification(self):
        q = np.ones((5, 11))
        p, m = combine(np.zeros((5, 1)), np.eye(5)[:, None], q[:, None])
        v = metrics(p, m, q, np.arange(5))
        np.testing.assert_allclose(v["rms"], 0)
        np.testing.assert_allclose(v["bits"], np.log2(5))
        np.testing.assert_allclose(v["relative"], 0)
