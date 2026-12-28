import unittest
import numpy as np
from angular_speed import delays, C, GRID, BASE, residual, fit, curve, grams


class AngularSpeed(unittest.TestCase):
    def test_echo_time(self):
        rx = np.array([[0.0, 0.0], [0.001, 0.0]])
        depth = 0.025
        for angles in [None, np.array([0.0, 0.05])]:
            tau = delays(rx, rx, np.zeros(2), np.array([0.0, 1.0]), depth, GRID, angles)
            np.testing.assert_allclose(tau[:, 0, 0], 2 * depth / C, rtol=1e-12)
            self.assertGreater(np.ptp(tau[:, 0, 1]), 1e-10)

    def test_complex_error(self):
        rng = np.random.default_rng(16)
        m = rng.normal(size=(64, 3)) + 1j * rng.normal(size=(64, 3))
        w = np.array([0.5 - 0.1j, 0.25 + 0.3j])
        g = m.conj().T @ m
        self.assertAlmostEqual(residual(g, w), np.sum(abs(m[:, 0] - m[:, 1:] @ w) ** 2))

    def test_source_scale(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(len(GRID), 3, 11, 16)) + 1j * rng.normal(
            size=(len(GRID), 3, 11, 16)
        )
        args = [
            np.linspace(-0.5, 0.5, 16),
            np.linspace(-0.1, 0.1, 11),
            5,
            1,
            True,
            np.arange(16),
            np.arange(11),
        ]
        a = grams(z, *args)
        z[:, :, 5] *= 2
        b = grams(z, *args)
        np.testing.assert_allclose(b[..., 1:, 1:], a[..., 1:, 1:])
        np.testing.assert_allclose(b[..., 0, 0], 4 * a[..., 0, 0])
