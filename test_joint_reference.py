import unittest
import numpy as np
from joint_reference import (
    design,
    likelihood,
    posterior,
    C,
    SPEED,
    PITCH,
    POWER,
    cn,
    adj,
)


class Reference(unittest.TestCase):
    def test_complex_marginal(self):
        g = np.random.default_rng(905)
        a = cn(g, (1, 1, 3, 5, 4))
        y = cn(g, (2, 3, 5))
        log = likelihood(a, y)
        for j, r in enumerate(POWER):
            K = (1 - r) * np.eye(5) + r * (a @ adj(a))[0, 0]
            direct = -(
                np.linalg.slogdet(K)[1].sum()
                + np.einsum("bfi,fij,bfj->b", y.conj(), np.linalg.inv(K), y).real
            )
            np.testing.assert_allclose(log[:, 0, 0, j], direct)

    def test_prior(self):
        L = np.zeros((4, len(SPEED), len(PITCH), len(POWER)))
        p = posterior(L, "Joint")
        self.assertAlmostEqual(p["pitch"], 1.0)
        self.assertAlmostEqual(sum(map(sum, p["prob"])), 1.0)
        self.assertAlmostEqual(p["signal"][0], np.mean(POWER))
        self.assertAlmostEqual(posterior(L, "Fixed")["pitch_sd"], 0.0)
        self.assertAlmostEqual(posterior(L, "Flat")["mean"], np.mean(SPEED))

    def test_nominal(self):
        rx = np.stack([np.arange(-4, 4) * 0.0004, np.zeros(8)], 1)
        t = dict(
            freq=np.array([3.0e6, 4.0e6, 5.0e6]),
            depth=0.02,
            center=np.zeros(2),
            normal=np.array([0.0, 1.0]),
            rx=rx,
            tx=rx[::2],
        )
        for ang in [np.array([]), np.linspace(-0.04, 0.04, 4)]:
            A = design(dict(t, ang=ang), np.array([C]), np.array([1.0]))
            np.testing.assert_allclose((abs(A) ** 2).sum(-1), 1)
            np.testing.assert_allclose(A[..., 25], 1 / np.sqrt(51), atol=1.0e-10)
