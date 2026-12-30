import unittest
import numpy as np
from multivariate_rf import added, covariance, candidates, intervals


class RFTests(unittest.TestCase):
    def test_split(self):
        records = list(added())
        self.assertEqual(len(set(x[1] for x in records)), 88)
        self.assertEqual(sum(x[0] == "new" for x in records), 24)
        for split, i, name, j, amp in records:
            self.assertEqual(split == "new", name == "Unseen")
            self.assertEqual(split == "new", j >= 8)

    def test_conditioning(self):
        f = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [2.0, 1.0, 1.0, 2.0]])
        p = dict(F=f, E=np.eye(3, 16))
        a, b, c = [covariance(p, f, k) for k in ("Pooled", "Geometry", "Full")]
        np.testing.assert_allclose(a[0], a[2])
        np.testing.assert_allclose(b[0], b[1])
        self.assertFalse(np.allclose(b[1], b[2]))
        self.assertFalse(np.allclose(c[0], c[1]))
        self.assertTrue(np.all(np.linalg.eigvalsh(c) > 0))

    def test_discrete_scores(self):
        grid, a = candidates()
        p = np.zeros_like(a, dtype=float)
        p[0] = 1
        score = intervals(p[None, :], 60 * grid[:1], a[:1] + 2)
        np.testing.assert_allclose(score, [[a[0], a[0], a[0], 2]])
