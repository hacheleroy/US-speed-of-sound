import unittest
import numpy as np
from aperture.band import times, reflect, TX
from aperture.focus import times as legacy
from aperture.study import representation


class BandTests(unittest.TestCase):
    def test_geometry(self):
        np.testing.assert_allclose(times()[:, 6:11], legacy())
        self.assertEqual(len(set(TX)), 30)

    def test_embedding(self):
        a = np.random.default_rng(12).normal(size=(1, 3, 3, 17, 30)).astype("complex64")
        keep = np.tile(abs(np.arange(-8, 9)) <= 2, 4)
        np.testing.assert_allclose(
            representation(a)[:, keep], representation(a[..., 6:11, :]), atol=1e-6
        )

    def test_superposition(self):
        rng = np.random.default_rng(48)
        a, b = rng.normal(size=(2, 65)) + 1j * rng.normal(size=(2, 65))
        np.testing.assert_allclose(
            reflect(1550, a + b), reflect(1550, a) + reflect(1550, b), atol=1e-12
        )
