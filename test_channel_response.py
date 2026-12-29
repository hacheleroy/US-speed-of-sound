import unittest
import numpy as np
from channel_response import HIDDEN, channels, train, predict, normalize, reference


class Channel(unittest.TestCase):
    def test_bank_separable(self):
        a = channels(4, np.random.default_rng(42))
        np.testing.assert_allclose(a * a[:, 0:1, 0:1], a[:, 0:1] * a[:, :, 0:1])
        self.assertEqual(HIDDEN.sum(), 8)
        self.assertFalse(HIDDEN[:, ::2].any())

    def test_mask(self):
        a = channels(16, np.random.default_rng(32))
        net = train(a, np.ones((16, 4)), np.zeros(16))
        x = a[:2].copy()
        old = predict(net, normalize(x), 4, 4)
        x[:, HIDDEN] = 42
        new = predict(net, normalize(x), 4, 4)
        for m, n in zip(old, new):
            np.testing.assert_allclose(m, n)

    def test_held_out(self):
        x = channels(15, np.random.default_rng(23))
        bank = {"a": x, "b": x * 1j, "c": x.copy()}
        r = reference(bank, "c")
        bank["c"] *= 3j
        np.testing.assert_allclose(r, reference(bank, "c"))
