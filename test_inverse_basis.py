import unittest
import numpy as np
from inverse_basis import learn, project, maps, observe, means, basis
from learned_contrast import infer


class Checks(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(781)
        self.v = maps(self.g, 120)
        self.x = self.v + self.g.normal(size=self.v.shape)

    def test_rank(self):
        w, q = learn(self.x, self.v)
        for r in (2, 4):
            self.assertEqual(np.linalg.matrix_rank(project(self.x @ w, q, r)), r)

    def test_minimum(self):
        w, q = learn(self.x, self.v)
        loss = lambda b: np.linalg.norm(self.v - project(self.x @ w, b, 2))
        self.assertLessEqual(loss(q), loss(basis(self.v)) + 1e-8)

    def test_lstsq(self):
        w, q = learn(self.x, self.v)
        np.testing.assert_allclose(project(self.x @ w, q, 6), self.x @ w, atol=1e-8)
        np.testing.assert_allclose(self.x.T @ (self.v - self.x @ w), 0, atol=1e-8)

    def test_stream(self):
        y = observe(self.g, self.v[:4])
        s = self.g.integers(-1, 2, len(self.v))
        a = means(y, [(self.v, s)])[0]
        np.testing.assert_allclose(a, infer(self.v, s, y)[0], atol=1e-8)
