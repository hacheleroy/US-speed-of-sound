import unittest
import numpy as np
from masked_field import Field, phase, normalize, HIDDEN, GRID
from channel_response import reference


class Masked(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(42)
        self.bank = {
            k: normalize(
                g.normal(size=(24, 4, 8, 12)) + 1j * g.normal(size=(24, 4, 8, 12))
            )
            for k in "abc"
        }
        self.net = Field(self.bank["a"], self.bank["b"])

    def test_masks(self):
        x = self.bank["c"]
        np.testing.assert_allclose(self.net.audit(x)["nmse"], reference(self.bank, "c"))
        y = x.copy()
        y[:, HIDDEN] = 42.0
        np.testing.assert_allclose(self.net.mean(x), self.net.mean(normalize(y)))

    def test_sampling(self):
        x = self.bank["c"][:1]
        z = (self.net.sample(x, 10000, 66) - self.net.mean(x))[:, 0, :4]
        np.testing.assert_allclose(
            z.conj().T @ z / len(z), self.net.C[:4, :4], atol=0.06
        )

    def test_perturbation(self):
        np.testing.assert_allclose(phase(3, 1540), 1.0)
        a = phase(1, 1460)
        np.testing.assert_allclose(abs(a), 1.0)
        self.assertLess(np.linalg.norm(a - 1), np.linalg.norm(phase(5, 1460) - 1))
