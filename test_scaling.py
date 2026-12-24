import unittest
import numpy as np
from scipy.special import softmax

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Install the CPU benchmark requirements")
import scaling as s


class ScalingTests(unittest.TestCase):
    def test_posterior_matches_full_measurements(self):
        r = s.design(6)
        y = np.random.default_rng(1).normal(size=(3, len(r)))
        signs, p = s.exact(y@r, s.interaction(r))
        prior = .4*(signs[:, 1:]*signs[:, :-1]).sum(1)
        logp = prior-.5*((y[:, None]-signs@r.T)**2).sum(2)
        np.testing.assert_allclose(p, softmax(logp, axis=1), atol=1e-12)

    def test_inverse_and_change_of_variables(self):
        torch.manual_seed(2)
        model = s.RealNVP(3).double()
        h, x = torch.randn(2, 1, 3, dtype=torch.float64)
        z, ld = model(h, x)
        inv, back = model(h, z, inverse=True)
        torch.testing.assert_close(x, inv)
        torch.testing.assert_close(ld, -back)
        jac = torch.autograd.functional.jacobian(lambda v: model(h, v)[0], x)
        torch.testing.assert_close(ld[0], torch.linalg.slogdet(jac.reshape(3, 3))[1])

    def test_dimension_and_positive_covariance(self):
        r = s.design(16)
        self.assertEqual(np.linalg.matrix_rank(r), 16)
        self.assertTrue(np.all(np.linalg.eigvalsh(r.T@r) > 0))

    def test_sample(self):
        r = s.design(3)
        data = s.simulate(r, s.BATCH, 3)
        h = data[0][:5]
        for kind in ['Hybrid', 'Flow', 'NVP', 'Guided']:
            net = s.train(kind, 3, data, 4, steps=1) if kind != 'Guided' else None
            x = s.draw(kind, net, h, torch.Tensor(s.interaction(r)), torch.zeros(5, 6, 3), 9)
            self.assertEqual(x.shape, (5, 6, 3))
            self.assertTrue(np.isfinite(x).all())
            if kind == 'Hybrid':
                np.testing.assert_allclose(abs(x), s.SCALE)
