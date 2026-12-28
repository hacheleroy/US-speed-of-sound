import unittest
import numpy as np
from reflectivity_information import factors, whiten, eliminate, accumulate


class Information(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(1)
        self.cn = lambda *s: g.normal(size=s) + 1j * g.normal(size=s)

    def test_calibration(self):
        j = self.cn(17, 5)
        m = self.cn(17, 7)
        for t in (0.0, 0.1, 1.0):
            a = whiten(j, factors(m), t, 0.3)
            b = np.linalg.solve(0.09 * np.eye(17) + t * t * m @ m.conj().T, j)
            np.testing.assert_allclose(a.conj().T @ a, j.conj().T @ b, atol=1.0e-10)

    def test_projection(self):
        m = self.cn(14, 7)
        np.testing.assert_allclose(whiten(m, factors(m), None, 0.1), 0, atol=1.0e-11)
        np.testing.assert_allclose(
            whiten(m, factors(self.cn(14, 20)), None, 0.1), 0, atol=1.0e-11
        )

    def test_shared_screen(self):
        h = np.zeros((7, 7))
        j = []
        for i in range(3):
            a = self.cn(31, 5).real
            ids = [i, 3, 4, 5, 6]
            h[np.ix_(ids, ids)] += a.T @ a
            z = np.zeros((31, 7))
            z[:, ids] = a
            j.append(z)
        q = np.vstack(j)
        np.testing.assert_allclose(
            np.linalg.inv(eliminate(h)), np.linalg.inv(q.T @ q)[:3, :3]
        )

    def test_loss(self):
        m = self.cn(3, 32, 39)
        y = m @ self.cn(39, 2)
        g = self.cn(3, 32, 5).real
        h = np.array(list(accumulate(m, g, y, 4, 0.1)))
        self.assertTrue((np.linalg.eigvalsh(h[:-1] - h[1:]) >= -1.0e-6).all())
        np.testing.assert_allclose(h[-1], 0, atol=1.0e-12)
