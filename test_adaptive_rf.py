import unittest
import numpy as np
from adaptive_rf import (
    features,
    HIDDEN,
    mixture_nll,
    geometry,
    RX,
    STEP,
    train,
    softmax,
)


class Adapt(unittest.TestCase):
    def test_mask(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 4, 8, 12)) + 1j * rng.normal(size=(8, 4, 8, 12))
        a = features(x)
        x[:, HIDDEN] = np.nan
        np.testing.assert_array_equal(a, features(x))
        self.assertTrue(np.all(np.isfinite(a)))

    def test_gate(self):
        a = np.array([[1, -1], [1, 1.0]])
        pred = np.tile(np.array([[[-8.0], [8.0]]]), (2, 1, 1))
        w = softmax(a @ train(a, pred, np.array([[-8.0], [8.0]])), axis=1)
        self.assertTrue((w.diagonal() > 0.9).all())
        np.testing.assert_allclose(mixture_nll(w, np.ones_like(w) * 38), 38)
        np.testing.assert_allclose(
            mixture_nll(np.eye(2), np.array([[40.0, 1.0], [1.0, 40.0]])), 40.0
        )

    def test_geometry(self):
        x, z = geometry(RX, "Convex").T
        np.testing.assert_allclose(np.diff(x), 1.25)
        self.assertGreater(np.ptp(z), STEP)
        np.testing.assert_allclose(np.diff(geometry(RX, "Narrow")[:, 0]), 0.75)
