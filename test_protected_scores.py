from speed_likelihood import HIDDEN
import unittest
import numpy as np
from protected_scores import (
    protect,
    Density,
    D,
    score_map,
    fisher,
    Forward,
    pack,
)


class Protected(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(42)
        self.x = r.normal(size=(30, 4, 8, 12)) + 1j * r.normal(size=(30, 4, 8, 12))
        f = Forward(pack(self.x), r.normal(size=(30, 8)), 5)
        self.base = f.model()
        self.shift = f.model(pack(self.x * 2j), 0.9)
        self.net = protect(self.base, self.shift)

    def test_information(self):
        np.testing.assert_allclose(fisher(self.base), fisher(self.net), atol=1.0e-7)
        self.assertGreater(np.linalg.norm(fisher(self.shift) - fisher(self.net)), 0.1)

    def test_ratio(self):
        x = pack(self.x)[:, :D]

        def lr(m):
            u = x - m.m[:D]
            return m.lik.logp(u - m.b[0, :D]) - m.lik.logp(u - m.b[1, :D])

        np.testing.assert_allclose(lr(self.net), lr(self.base), atol=1.0e-7)

    def test_hidden(self):
        x = self.x[:3].copy()
        z, s = self.net.score(x)
        x[:, HIDDEN] *= 2
        zp, t = self.net.score(x)
        np.testing.assert_allclose(z, zp)
        self.assertFalse(np.allclose(s["nmse"], t["nmse"]))

    def test_freeze_delay_evidence(self):
        from protected_scores import freeze_observed

        m = freeze_observed(self.base, self.shift)
        z, t = m.score(self.x[:3])
        v, s = self.base.score(self.x[:3])
        np.testing.assert_allclose(v, z, atol=1.0e-7)
        self.assertFalse(np.allclose(t["nll"], s["nll"]))
