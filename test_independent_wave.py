import unittest, tempfile
import numpy as np
from independent_wave import (
    compile_solver,
    solve_fields,
    discrepancy,
    phase_covariance,
    marginal_curve,
    CAND,
)


class Wave(unittest.TestCase):
    def test_tangent(self):
        with tempfile.TemporaryDirectory() as d:
            y, b = solve_fields(compile_solver(d), 0.2, 54, 1540, 0, [0.01, 0.08])
        self.assertTrue(np.all(np.isfinite(y)))
        errors = [
            np.linalg.norm(a - k * b) / np.linalg.norm(a)
            for a, k in zip(y, [0.01, 0.08])
        ]
        self.assertLess(errors[0], 0.04)
        self.assertGreater(errors[1], 3 * errors[0])

    def test_band_scale(self):
        g = np.random.default_rng(42)
        y = g.normal(size=(3, 4, 8)) + 1j * g.normal(size=(3, 4, 8))
        a = np.array([1j, 3, -1.2j])[:, None, None]
        self.assertLess(discrepancy(y * a, y), 1.0e-12)
        k = phase_covariance(0)
        self.assertEqual(k.shape, (len(CAND), 3, 32, 32))
        np.testing.assert_allclose(
            marginal_curve(k, y), marginal_curve(k, y * a), atol=1.0e-9
        )

    def test_grid_check(self):
        with self.assertRaises(ValueError):
            solve_fields(None, 0.5, 54, 1540, 0)
