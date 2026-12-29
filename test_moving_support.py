import unittest
import numpy as np
from moving_support import SHAPE, ROI, MAIN, H, medium, center, bmode, estimate, smooth
from neural_scattering import predict


class Support(unittest.TestCase):
    def test_disjoint(self):
        r = np.random.default_rng(59)
        data = r.normal(size=(2, 4, 8, 501)) + 1j * r.normal(size=(2, 4, 8, 501))
        a = bmode(data)
        data[:, MAIN] = 0
        np.testing.assert_array_equal(a, bmode(data))
        self.assertEqual(a.shape, (2, 1, 22, 37))
        np.testing.assert_allclose(a, bmode(3j * data), atol=2.0e-5)

    def test_location(self):
        a, b = [medium(i)[2][ROI] for i in [3, 20]]
        self.assertEqual(a.shape, SHAPE)
        self.assertGreater(np.linalg.norm(a - b), 1.0)
        p = np.zeros((2, *SHAPE))
        p[0, 0, 0] = 1
        p[1, 5, 9] = 2
        np.testing.assert_allclose(center(p.reshape(2, -1)), [[0, 0], [9 * H, 5 * H]])

    def test_fixed_envelope(self):
        r = np.random.default_rng(59)
        G = r.normal(size=(5, 4, np.prod(SHAPE)))
        Y = r.normal(size=(3, 4))
        sd = r.random(G.shape[-1])

        def op(a, adj):
            return smooth(a * sd, 0.16, 1.0) if adj else sd * smooth(a, 0.16, 1.0)

        p, m = predict(G, Y, op)
        p2, m2 = estimate(G, Y, np.tile(sd, (len(Y), 1)), 0.16)
        np.testing.assert_allclose(p, p2)
        np.testing.assert_allclose(m, m2, atol=1e-10)
