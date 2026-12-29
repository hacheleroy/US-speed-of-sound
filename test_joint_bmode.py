import unittest
import numpy as np
from joint_bmode import MAIN, AUX, variance, infer, split, bmode


class Joint(unittest.TestCase):
    def test_aperture(self):
        self.assertFalse(set(MAIN) & set(AUX))
        a = np.ones((5, 3, 4, 8, 2), complex)
        y = np.ones((2, 3, 4, 8), complex)
        ref = bmode(*split(a, y, AUX))
        y[:, :, MAIN] = 100
        np.testing.assert_array_equal(ref, bmode(*split(a, y, AUX)))

    def test_uncertainty(self):
        table = np.array([[0, 1, 0.1], [10, 1, 1.0]])
        x = np.array([0, 10])
        clear = variance(x, table, 0)
        noisy = variance(x, table, 1e6)
        np.testing.assert_allclose(noisy, 0.55)
        self.assertGreater(np.ptp(clear), 0.8)

    def test_joint(self):
        r = np.random.default_rng(42)
        B = r.normal(size=(6, 10))
        v = r.random(10)
        y = r.normal(size=6)
        ll, m = infer(B, y, v)
        np.testing.assert_allclose(
            m, np.linalg.solve(B.T @ B + np.diag(1 / v), B.T @ y)
        )
        K = B @ np.diag(v) @ B.T + np.eye(6)
        self.assertAlmostEqual(
            ll, -0.5 * (np.linalg.slogdet(K)[1] + y @ np.linalg.solve(K, y))
        )
