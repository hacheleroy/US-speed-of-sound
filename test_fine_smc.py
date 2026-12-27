import unittest
import numpy as np
from fine_smc import PAIRS, POINTS, D, project, design, reference, collapse, SIGMA


class Fine(unittest.TestCase):
    def test_rays(self):
        x, z = POINTS.T
        d = np.hypot(PAIRS[:, :, None] - x, z).sum(1)
        np.testing.assert_allclose(D.sum(2), d)
        self.assertTrue((D >= 0).all())

    def test_projection(self):
        a = np.random.default_rng(1).normal(size=(10, 24))
        np.testing.assert_allclose(project(project(a)), project(a))
        np.testing.assert_allclose(project(a).mean(1), a.mean(1))
        np.testing.assert_allclose(reference(np.ones((640, 128)) * 1500), 0)

    def test_likelihood(self):
        g = np.random.default_rng(2)
        A = design(g.normal(size=(5, 24)) * 20, g.normal(size=5))
        y = g.normal(size=24) + 1j * g.normal(size=24)
        c = A @ A.conj().transpose(0, 2, 1) + SIGMA**2 * np.eye(24)
        direct = -(y.conj() @ np.linalg.inv(c) @ y).real - np.linalg.slogdet(c)[1]
        score = collapse(A, y)[0]
        np.testing.assert_allclose(direct - direct[0], score - score[0], atol=1e-8)
