import unittest
from local_spectrum import *
from spectral_prior import predict


class LocalSpectrumTest(unittest.TestCase):
    def test_kernel(self):
        f = np.eye(3)
        w = weights(f, f[1])
        self.assertEqual(w.argmax(), 1)
        self.assertAlmostEqual(w.sum(), 1)

    def test_prediction(self):
        g = np.random.default_rng(41)
        z = g.normal(size=(96, 18)) + 1j * g.normal(size=(96, 18))
        K = z @ z.conj().T
        y = g.normal(size=96) + 1j * g.normal(size=96)
        for l, e in zip(RIDGE, losses(K, y, RIDGE)):
            pred = predict(K, y[TRAIN], l) if l else np.zeros(len(TEST))
            self.assertAlmostEqual(
                e, np.linalg.norm(pred - y[TEST]) ** 2 / np.linalg.norm(y[TEST]) ** 2
            )

    def test_hidden_data(self):
        from spectral_prior import normalize

        g = np.random.default_rng(7)
        a = g.normal(size=(3, 32, 8)) + 1j * g.normal(size=(3, 32, 8))
        y = g.normal(size=96) + 1j * g.normal(size=96)
        z = y.copy()
        z[TEST] *= 300
        np.testing.assert_allclose(moments(a, normalize(y)), moments(a, normalize(z)))
        np.testing.assert_allclose(
            normalize(y).ravel()[TRAIN], normalize(z).ravel()[TRAIN]
        )
