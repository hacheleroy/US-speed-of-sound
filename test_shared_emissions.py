import unittest
import numpy as np
from scipy.special import softmax
from shared_emissions import bmode, templates, proposal, correct, integrate


class Shared(unittest.TestCase):
    def test_same_observations(self):
        r = np.random.default_rng(42)
        y = r.normal(size=(1, 4, 8, 501)) + 1j * r.normal(size=(1, 4, 8, 501))
        b = bmode(y).numpy()
        y[..., 12] = 1e6
        np.testing.assert_allclose(bmode(3 * y), b, atol=1.0e-6)
        for k in range(4):
            a = y.copy()
            a[:, k] = 0
            self.assertGreater(abs(bmode(a).numpy() - b).max(), 0.01)

    def test_correction(self):
        Q = np.random.default_rng(67).normal(size=(3, 43, 73))
        p, bank = templates(Q)
        np.testing.assert_allclose(bank.sum(1), p.sum())
        r = proposal(bank / bank.sum(1, keepdims=True), bank)
        np.testing.assert_allclose(r.sum(1), 1)
        self.assertTrue((r >= 0.05 - 1e-10).all())
        e = np.array([2.0, -1.0, 3.0])
        np.testing.assert_allclose(correct(e, r, 100 * r), np.tile(softmax(e), (3, 1)))

    def test_no_signal(self):
        ev, p, m = integrate(
            np.zeros((5, 2, 3139)), np.ones((2, 2)), np.ones((3, 3139)), 0.0
        )
        np.testing.assert_allclose(p, 0.2)
        np.testing.assert_allclose(m, 0)
        np.testing.assert_allclose(softmax(ev, 1), 1 / 3)
