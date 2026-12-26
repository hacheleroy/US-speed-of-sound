import unittest
import numpy as np
from two_modes import data, state, solve, evidence, BASIS
from continuous_echo import design, collapse


class ModeTests(unittest.TestCase):
    def test_contrasts(self):
        np.testing.assert_allclose(BASIS.sum(1), 0)
        np.testing.assert_allclose(BASIS @ BASIS.T, np.diag([4, 6]))

    def test_evidence(self):
        y, ab, j = data(n=4)
        a = design(state(ab, 1))
        z = evidence(y, ab, 1)
        for i in range(len(y)):
            np.testing.assert_allclose(z[:, i], collapse(a, y[i])[0], rtol=1e-8)

    def test_mixture(self):
        y, _, j = data(n=4)
        out, p, s = solve(y, j, 31)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertTrue(np.all(s >= 0))
        mu = np.array([solve(y, 0 * j + k, 31)[0]["oracle"] for k in range(3)])
        np.testing.assert_allclose(mu[1], out["fixed"])
        np.testing.assert_allclose(
            (mu.transpose(1, 0, 2) * p[:, :, None]).sum(1), out["mixture"]
        )

    def test_restricted(self):
        y, _, j = data(n=4)
        out, _, s = solve(y, j, 31, True)
        np.testing.assert_allclose(s[:, 1], 0)
        np.testing.assert_allclose(out["mixture"][:, 1], 0)
