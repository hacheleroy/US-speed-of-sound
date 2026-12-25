import unittest
import numpy as np
from joint_echo import *


class JointTests(unittest.TestCase):
    def test_lengths(self):
        pairs, f = layout("spread")
        r = lengths(pairs, POINTS)
        self.assertTrue((r >= 0).all())
        np.testing.assert_allclose(
            r.sum(2), 2 * np.hypot(pairs[:, 0, None] - POINTS[:, 0], POINTS[:, 1])
        )

    def test_dense(self):
        pairs, f = layout("spread")
        a = operator(MAPS[::120], pairs, f)
        b = operator(MAPS[::120], HELD, [4.5, 5.5])
        g = np.random.default_rng(43)
        y = cn(g, (3, 24))
        p, r, h = posterior(a, y, b)
        c = a @ a.conj().transpose(0, 2, 1) + np.eye(24) * SIGMA**2
        z = np.linalg.solve(c, y.T)
        q = softmax(
            -(z * y.T.conj()).sum(1).real - np.linalg.slogdet(c)[1][:, None], axis=0
        )
        means = a.conj().transpose(0, 2, 1) @ z
        np.testing.assert_allclose(q.T, p, atol=1.0e-10)
        np.testing.assert_allclose(r, (q[:, None, :] * means).sum(0).T, atol=1.0e-10)
        np.testing.assert_allclose(
            h, (q[:, None, :] * (b @ means)).sum(0).T, atol=1.0e-10
        )

    def test_no_signal(self):
        p, r, h = posterior(np.zeros((7, 3, 2)), np.ones((4, 3)), np.zeros((7, 4, 2)))
        np.testing.assert_allclose(p, 1 / 7)
        np.testing.assert_allclose(r, 0)


class PhaseTests(unittest.TestCase):
    def test_limit(self):
        pairs, f = layout("spread")
        a = operator(MAPS[::81], pairs, f)
        b = operator(MAPS[::81], HELD, [4.5, 5.5])
        y = cn(np.random.default_rng(42), (8, 24))
        for x, z in zip(robust(a, b, y, pairs, f, 0), posterior(a, y, b)):
            np.testing.assert_allclose(x, z, atol=1.0e-10)
