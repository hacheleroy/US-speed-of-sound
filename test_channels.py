import unittest
import numpy as np
from channel_math import (
    masks,
    loss_table,
    regression_stats,
    regression,
    wave_errors,
    predict,
)


class Masked(unittest.TestCase):
    def test_disjoint_and_no_leak(self):
        n = 32
        s, v, t = masks(n)
        np.testing.assert_array_equal(np.sort(np.r_[s, v, t]), np.arange(n))
        rx = np.column_stack([np.arange(-16, 16) * 0.0003, np.zeros(n)])
        a = np.random.default_rng(4).normal(size=(1, n, 400))
        args = (
            rx,
            np.zeros(2),
            np.array([[0.0, 0.012]]),
            0.012,
            np.array([0.012 / 1540]),
            10e6,
        )

        def run():
            return (
                loss_table(a, *args, 0),
                regression_stats(a, *args, 0),
                wave_errors(a, *args, 30, np.array([1450.0, 1550.0]))[0],
            )

        first = run()
        a[:, t] *= -10
        for x, y in zip(first, run()):
            np.testing.assert_array_equal(x, y)
        a[:] = a[:, 0:1]
        stats = np.array([[regression_stats(a, *args, f) for f in range(2)]])
        self.assertLess(regression(stats), 1e-3)
        self.assertAlmostEqual(loss_table(a, *args, 0)[0], 0)

    def test_shift_sign_and_units(self):
        t = np.arange(120)
        y = np.cos(0.6 * t)
        x = np.cos(0.6 * (t - 4))
        idx = t[20:90]
        p = predict(
            x[None, None, None],
            np.array([[[0.0006]]]),
            1e7,
            idx[None, None],
            np.array([1500.0, 1600.0]),
        )
        np.testing.assert_allclose(p[0, 0, 0], y[idx], atol=1e-12)
        self.assertGreater(abs(p[1, 0, 0] - y[idx]).mean(), 0.05)
