import unittest
from delay_modes import *


class Modes(unittest.TestCase):
    def test_projection(self):
        g = np.random.default_rng(77)
        a = g.normal(size=(48, 17)) + 1j * g.normal(size=(48, 17))
        u = basis(a)
        np.testing.assert_allclose(project(u, a), 0, atol=1e-12)
        q = g.normal(size=(48, 4)) + 1j * g.normal(size=(48, 4))
        np.testing.assert_allclose(project(u, project(u, q)), project(u, q), atol=1e-12)
        self.assertTrue((energy(project(u, q)) <= energy(q)).all())

    def test_gauge(self):
        rng = np.random.default_rng(257)

        def array(n):
            return np.c_[np.linspace(-0.007, 0.007, n), np.zeros(n)]

        t = dict(
            tx=array(4),
            rx=array(8),
            normal=np.array([0.0, 1.0]),
            center=np.zeros(2),
            depth=0.023,
            ang=np.array([]),
            freq=np.array([4e6, 5e6, 6e6]),
            y=rng.normal(size=(3, 8, 4)) + 1j * rng.normal(size=(3, 8, 4)),
        )
        for ang in [np.array([]), np.deg2rad([-3.0, -1.0, 1.0, 3.0])]:
            t["ang"] = ang
            r = diagnostic(t, rng)
            self.assertLess(max(r["Shared"]["fraction"][:2]), 1e-15)
            self.assertGreater(r["NoShift"]["fraction"][1], 0.01)
            self.assertGreater(r["Shared"]["fraction"][3], 0.01)
            self.assertLess(r["Shared"]["clean_mse"], 0.15**2)
