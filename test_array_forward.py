import unittest
import numpy as np
from array_forward import coords, TRAIN, weights, TX, RX, geometry, descriptor
from adaptive_rf import geometry as original


class ArrayModel(unittest.TestCase):
    def test_matched(self):
        for name in ["Narrow", "Convex"]:
            for a in [TX, RX]:
                np.testing.assert_array_equal(geometry(a, name), original(a, name))
        for a in [TX, RX]:
            np.testing.assert_array_equal(geometry(a, "Linear")[:, 0], a)

    def test_interpolation(self):
        bank = np.stack([coords(k) for k in TRAIN])
        for j, g in enumerate(bank):
            w = weights(g, bank)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertEqual(w.argmax(), j)
            self.assertGreater(w[j], 0.75)
        self.assertNotIn("Unseen", TRAIN)
        q = coords("Unseen")
        self.assertTrue((np.linalg.norm(bank - q, axis=1) > 0).all())
        np.testing.assert_allclose(weights(q, bank[::-1]), weights(q, bank)[::-1])

    def test_translation(self):
        points = [geometry(a, "Convex") + np.array([2.0, -3.0]) for a in [TX, RX]]
        np.testing.assert_allclose(descriptor(points), coords("Convex"))
