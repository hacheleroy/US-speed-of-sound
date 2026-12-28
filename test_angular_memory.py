import unittest
import numpy as np
from angular_memory import fit, evaluate, focused, interpolate


class Angular(unittest.TestCase):
    def test_phase(self):
        # A delayed narrowband signal should have the same residual phase.
        fs = 25e6
        fc = 20 * fs / 101  # exact bin of the 101-point window
        delay = np.array([[10e-6, 11.38e-6]])
        t = np.arange(501) / fs
        data = np.cos(2 * np.pi * fc * (t - delay[..., None]))
        f = focused(data, fs, fc, delay)
        np.testing.assert_allclose(f[1, 0], f[1, 1], rtol=0.003)
        x = np.array([0.4, 0.1, -0.2])
        np.testing.assert_allclose(
            interpolate(np.array([0.22]), x, 1 + 2j * x), 1 + 0.44j
        )

    def test_complex_prediction(self):
        rng = np.random.default_rng(413)
        a = rng.normal(size=(3, 120, 2)) + 1j * rng.normal(size=(3, 120, 2))
        w = np.array([0.4 - 0.2j, -0.6 + 0.3j])
        y = a @ w
        z = np.concatenate((y[..., None], a), 2)
        mat = z.conj().transpose(0, 2, 1) @ z
        mat /= mat[:, 0, 0].real.sum()
        est = fit(mat, [1, 2])
        np.testing.assert_allclose(est, np.tile(w, (3, 1)), atol=0.0001)
        self.assertAlmostEqual(evaluate(mat, est, [1, 2])["nmse"], 0)
        self.assertAlmostEqual(evaluate(mat, est * 0, [1, 2])["nmse"], 1)
