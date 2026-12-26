import unittest
import numpy as np
from learned_contrast import maps, op, subspace, BASIS, likelihood, infer
from continuous_echo import cn, collapse, SIGMA


class Contrast(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(567)
        self.v = maps(g, 25)
        self.j = g.integers(-1, 2, 25)
        self.y = cn(g, (4, 24))

    def test_center(self):
        for v in [self.v, maps(np.random.default_rng(32), 5, True)]:
            np.testing.assert_allclose(v.mean(1), 0, atol=1e-10)

    def test_projection(self):
        f = subspace(BASIS)
        np.testing.assert_allclose(f(f(self.v)), f(self.v), atol=1e-10)
        np.testing.assert_allclose(f(BASIS), BASIS, atol=1e-10)

    def test_compare_to_woodbury(self):
        a = op(self.v, self.j)
        ll = likelihood(a, self.y)
        for v, row in zip(self.y, ll):
            score = collapse(a, v)[0]
            np.testing.assert_allclose(row - row[0], score - score[0], atol=1e-8)

    def test_duplicates(self):
        p, e = infer(self.v, self.j, self.y)
        q, g = infer(np.tile(self.v, (2, 1)), np.tile(self.j, 2), self.y)
        np.testing.assert_allclose(p, q)
        np.testing.assert_allclose(g, 2 * e)
