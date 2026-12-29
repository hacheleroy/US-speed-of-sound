import unittest
import numpy as np
from continuous_speed import conditional, draw, perturbation, fields


class Speed(unittest.TestCase):
    def test_joint_gaussian(self):
        g = np.random.default_rng(62)
        x = g.normal(size=(20, 4))
        y = g.normal(size=(20, 7))
        m, r = conditional(x, y, x, 0.1)
        a, b = x - x.mean(0), y - y.mean(0)
        G = np.linalg.inv(a.T @ a + 0.1 * (a * a).sum() / len(a) * np.eye(4))
        np.testing.assert_allclose(m, y.mean(0) + a @ G @ a.T @ b)
        np.testing.assert_allclose(r.T @ r, (b.T @ b - b.T @ a @ G @ a.T @ b) / 19)
        self.assertEqual(draw(m, r, 3, 1).shape, (3, 20, 7))

    def test_speeds(self):
        f = fields()
        self.assertEqual(f.shape, (224, 25, 65))
        self.assertTrue((abs(f[:192]) <= 120).all())
        np.testing.assert_allclose(perturbation(-1, f[0], f[1]), 0)
