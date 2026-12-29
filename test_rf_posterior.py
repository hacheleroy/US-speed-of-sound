import tempfile, unittest
import numpy as np
import torch
from independent_wave import solve_fields
from rf_posterior import broadband, compile_solver, focus, Joint, loss


class Posterior(unittest.TestCase):
    def test_old_frequencies(self):
        with tempfile.TemporaryDirectory() as d:
            f = compile_solver(d)
            a = broadband(f, 0)
            b, _ = solve_fields(f, 0.1, 5500, 1500, 100)
        self.assertEqual(a.shape, (2, 4, 8, 501))
        np.testing.assert_allclose(
            a[..., [15, 20, 25]].transpose(0, 3, 1, 2), b, rtol=2e-5, atol=1e-10
        )

    def test_all_channels(self):
        x = np.zeros((1, 4, 8, 501), complex)
        x[0, 2, 0, 23] = 1
        self.assertGreater(float(focus(x).abs().sum()), 1.0)
        self.assertEqual(float(focus(x, True).abs().sum()), 0.0)

    def test_joint_gradient(self):
        net = Joint()
        a, b, c = net(torch.randn(2, 5, 64, 22, 37))
        self.assertTrue(torch.all(c > 0))
        self.assertEqual(b.shape, (2, 5, 43, 73))
        loss(a, b, c, torch.tensor([0, 2]), torch.randn(2, 43, 73)).backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
