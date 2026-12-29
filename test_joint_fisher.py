import unittest
from types import SimpleNamespace
import numpy as np
from joint_fisher import (
    transport,
    information,
    eliminate,
    derivative,
    design,
    unpack,
    pack,
    D,
    solve,
)
from phase_delay import rotate


class Joint(unittest.TestCase):
    def test_derivative(self):
        r = np.random.default_rng(45)
        u = r.normal(size=(1, 768))
        self.assertEqual(np.linalg.matrix_rank(design()), 11)
        h = 1e-6
        numerical = (pack(rotate(unpack(u), -h)) - pack(rotate(unpack(u), h))) / (2 * h)
        np.testing.assert_allclose(
            numerical[0, :D], derivative(u[0, :D], design()[0]), atol=1e-8
        )

    def test_invariance(self):
        r = np.random.default_rng(21)

        def model():
            x = r.normal(size=(20, 30))
            return SimpleNamespace(c=x @ x.T, m=r.normal(size=20))

        s, t = model(), model()
        a, b = transport(s, t)
        np.testing.assert_allclose(a @ s.c @ a.T, t.c, atol=1e-10)
        v = r.normal(size=20)
        y = solve(a, v - b)
        v[12:] += 4
        np.testing.assert_allclose(solve(a, v - b)[:12], y[:12])
        j = r.normal(size=(5, 20))
        u = r.normal(size=(2, 20, 20))
        d = u + u.transpose(0, 2, 1)
        f = information(s.c, j, d)[1]
        g = information(t.c, j @ a.T, a @ d @ a.T)[1]
        np.testing.assert_allclose(f, g, atol=1e-10)
        e = eliminate(f, 3, 2)
        np.testing.assert_allclose(np.linalg.inv(e), np.linalg.inv(f)[:3, :3])
