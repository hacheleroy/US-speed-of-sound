import unittest
import numpy as np
from phase_delay import BANDS, Expert, infer, rotate, unpack, real, view


class Delay(unittest.TestCase):
    def test_roundtrip(self):
        z = np.random.default_rng(42).normal(size=(3, 4, 8, len(BANDS))) + 1j
        t = np.array([0.35, -0.2, 0.01])
        np.testing.assert_allclose(rotate(unpack(real(rotate(z, -t))), t), z)
        self.assertEqual(view(z, "One TX").shape, (3, 192))
        self.assertEqual(view(z, "Single bin").shape, (3, 64))

    def test_shift_equivariance(self):
        rng = np.random.default_rng(22)
        x = rng.normal(size=(8, 4, 8, len(BANDS))) + 1j
        net = Expert(view(x, "Full"), rng.normal(size=(8, 2)))
        grid = np.array([-0.15, 0, 0.2])
        a = infer(net, x, "Full", grid)
        b = infer(net, rotate(x, -0.1), "Full", grid + 0.1)
        for u, v in zip(a, b):
            np.testing.assert_allclose(u, v, atol=1e-8)
