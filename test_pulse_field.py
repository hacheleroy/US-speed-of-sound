import unittest
import numpy as np
from pulse_field import impulse, operator, blocks, conditional, C
from cross_band import collect


class Field(unittest.TestCase):
    def setUp(self):
        e = np.linspace(-0.003, 0.003, 8)
        rx = np.c_[e, e * 0]
        self.d = dict(
            depth=0.02,
            tx=rx[::2],
            rx=rx,
            center=np.zeros(2),
            normal=np.array([0.0, 1.0]),
            freq=np.array([4.0, 5.0, 6.0]) * 1e6,
            ang=np.empty(0),
        )

    def test_reference(self):
        d = self.d
        row, _ = collect(
            d["tx"],
            d["rx"],
            d["center"],
            d["normal"],
            d["depth"],
            d["freq"],
            None,
            np.zeros(96),
            0,
        )
        np.testing.assert_allclose(row[0]["A"], operator(d, "Line9"), atol=1e-12)

    def test_pulse(self):
        f = self.d["freq"]
        z = impulse(f, np.array([0.0, 1e-6, -1e-6]), 3)
        self.assertTrue(abs(z[1, 0]) > abs(z[0, 0]))
        np.testing.assert_allclose(z[:, 1], z[:, 2].conj(), atol=1e-9)

    def test_gaussian_conditioning(self):
        a = operator(self.d, "Line9")
        k, b = blocks(a)
        x = np.arange(48) + 1j
        u, v = [q.reshape(48, -1) for q in np.split(a, 2, axis=2)]
        forecast, _ = conditional(k, b, x, 0.12)
        np.testing.assert_allclose(
            forecast,
            v @ np.linalg.solve(u.conj().T @ u + 0.12 * np.eye(9), u.conj().T @ x),
            atol=1e-9,
        )
