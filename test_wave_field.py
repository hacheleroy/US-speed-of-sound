import unittest
import numpy as np
from wave_field import (
    C,
    BASE,
    SPEED,
    spectrum,
    operators,
    law,
    posterior,
    I,
    J,
    adj,
    cn,
)


class Waves(unittest.TestCase):
    def setUp(self):
        points = np.stack([np.arange(-4, 4) * 0.0004, np.zeros(8)], 1)
        self.t = dict(
            freq=np.array([3.0e6, 4.0e6, 5.0e6]),
            depth=0.02,
            center=np.zeros(2),
            normal=np.array([0.0, 1.0]),
            ang=np.array([]),
            rx=points,
            tx=points[::2],
        )

    def test_dispersion(self):
        t = self.t
        step = 1.0e-7
        mu = np.array([-0.31, 0.14, 0.4])
        points = np.array([[0, 0], [step, 0], [0, step]])
        u = spectrum(points, t, SPEED, mu)
        k = -np.angle(u[:, :, 1:] / u[:, :, :1]) / step
        freq = t["freq"]
        expected = (2 * np.pi * freq / SPEED[:, None]) ** 2
        np.testing.assert_allclose(
            (k**2).sum(2),
            np.broadcast_to(expected[..., None], u.shape[:2] + (3,)),
            rtol=1.0e-8,
        )
        np.testing.assert_allclose(k[0, :, 0], k[-1, :, 0], atol=1.0e-6)

    def test_nominal_and_power(self):
        g = np.random.default_rng(16)
        z = cn(g, (3, 32, 8))
        S = z @ adj(z)
        for ang in [np.array([]), np.linspace(-0.04, 0.04, 4)]:
            U, r = operators(dict(self.t, ang=ang), SPEED)
            np.testing.assert_allclose(
                U[BASE], np.broadcast_to(np.eye(32), U[BASE].shape), atol=1e-8
            )
            np.testing.assert_allclose(r[BASE], 1, atol=1e-9)
            K = law(S, U)
            self.assertGreater(np.linalg.eigvalsh(K).min(), 0.89999)
            d = np.trace(K, axis1=-2, axis2=-1)
            np.testing.assert_allclose(d, np.broadcast_to(d[BASE], d.shape))

    def test_hidden_and_prior(self):
        rng = np.random.default_rng(371)
        y = cn(rng, (1, 2, 3, 32))
        A = np.broadcast_to(np.eye(16), (len(SPEED), 2, 3, 16, 16))
        f = posterior(A)
        p = f(y[..., I])
        y[..., J] *= 5
        np.testing.assert_allclose(f(y[..., I]), p)
        self.assertAlmostEqual((p @ SPEED)[0], C)
        self.assertAlmostEqual(p.sum(), 1.0)
