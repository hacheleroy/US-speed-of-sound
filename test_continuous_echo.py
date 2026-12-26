import unittest
import numpy as np
from continuous_echo import design, collapse, smc
from joint_echo import layout, operator, SIGMA


class Checks(unittest.TestCase):
    def setUp(self):
        self.u = np.random.default_rng(42).normal(size=(4, 6))

    def test_zero_delay(self):
        a = design(self.u)
        np.testing.assert_allclose(
            operator(1540 + 22 * self.u, *layout("spread")), a, atol=1e-10
        )
        np.testing.assert_allclose(design(np.pad(self.u, ((0, 0), (0, 2)))), a)

    def test_dense(self):
        a = design(self.u)
        y = np.arange(24) / 10 + 1j
        ll, r = collapse(a, y)
        k = a @ a.conj().transpose(0, 2, 1) + SIGMA**2 * np.eye(24)
        z = np.linalg.inv(k) @ y
        direct = -(y.conj() * z).sum(-1).real - np.linalg.slogdet(k)[1]
        np.testing.assert_allclose(ll - ll[0], direct - direct[0], atol=1e-8)
        np.testing.assert_allclose(r, np.einsum("nfr,nf->nr", a.conj(), z), atol=1e-8)

    def test_sampling(self):
        s, r, p, _, _ = smc(np.zeros(24), 8, 71, 24)
        self.assertEqual(s.shape, (24, 6))
        np.testing.assert_allclose(r, 0)
        np.testing.assert_allclose(p, 0)

    def test_quadrature_against_dense_covariance(self):
        from contrast_control import state, solve
        from scipy.special import softmax

        y = np.random.default_rng(328).normal(size=(1, 24))
        a, b = [
            t.ravel() for t in np.meshgrid(np.linspace(-4, 4, 9), np.linspace(-4, 4, 9))
        ]
        m = design(state(a, b))
        k = m @ m.conj().transpose(0, 2, 1) + SIGMA**2 * np.eye(24)
        log = (
            -np.linalg.slogdet(k)[1]
            - (y @ (np.linalg.inv(k) @ y.T))[:, 0, 0].real
            - (a**2 + b**2) / 2
        )
        w = softmax(log - np.log(2) * ((abs(a) == 4).astype(float) + (abs(b) == 4)))
        ca, db = solve(y, 9, True)
        np.testing.assert_allclose([ca[0], db[0]], [22 * w @ a, 20 * w @ b], atol=1e-8)
