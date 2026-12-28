import numpy as np
from marginal_bands import objective, covariance, adj, score


def example():
    rng = np.random.default_rng(42)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(18)

    return cn((2, 3, 8, 4, 9)), cn((2, 3, 8, 4)), np.array([4.0, 5.0, 6.0]) * 1e6


import unittest


class NumericalTests(unittest.TestCase):
    def test_covariance(self):
        A, y, f = example()
        a = A.reshape(2, -1, 9)
        np.testing.assert_allclose(covariance(A, A, 1), a @ adj(a))
        assert np.max(abs(covariance(A, A, 0)[:, :32, 32:])) == 0
        assert np.linalg.eigvalsh(covariance(A, A, 0.6)).min() > -1e-10

    def test_gradient_and_centering(self):
        A, y, f = example()
        A = A[:, :, :, :2]
        inv = np.linalg.inv(covariance(A, A, 0.5) + 0.1 * np.eye(48))
        t = np.arange(16, dtype=float)
        obj = lambda u: objective(u, y[:, :, :, :2], inv, 2 * np.pi * f * 1e-9)
        np.testing.assert_allclose(obj(t)[0], obj(t + 1)[0])
        H = 1e-4 * np.eye(16)
        grad = np.array([(obj(t + h)[0] - obj(t - h)[0]) / 2e-4 for h in H])
        np.testing.assert_allclose(obj(t)[1], grad, atol=1e-7)

    def test_held_transmissions_excluded(self):
        A, y, f = example()
        res = score(A, y, f, None)
        y[:, :, :, 2:] *= 30
        alt = score(A, y, f, None)
        for k in res:
            for field in ("rho", "noise", "rms_ns", "score"):
                assert res[k][field] == alt[k][field]
            assert res[k]["nmse"] != alt[k]["nmse"]
