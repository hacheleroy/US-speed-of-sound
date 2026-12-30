import json, unittest
import numpy as np
import torch
from direct_change import (
    fresh,
    descriptors,
    network,
    distribution,
    targets,
    candidates,
    calibration,
    OUT,
)


class TestDirect(unittest.TestCase):
    def test_swap(self):
        x = np.ones((2, 21, 5))
        x[0, :, 0] = -1
        p = distribution(network(), x).reshape(2, 21, 41)
        np.testing.assert_allclose(p[0], p[1, :, ::-1], rtol=1e-5)
        np.testing.assert_allclose(p.sum((1, 2)), 1)

    def test_targets(self):
        grid, a = candidates()
        lab, proj = targets(60 * grid[:1], np.array([60]))
        self.assertAlmostEqual(lab.sum(), 1)
        np.testing.assert_allclose(proj[0, :41], a[:41])
        logits = torch.randn(2, len(a), requires_grad=True)
        loss = calibration(logits.softmax(1), torch.Tensor(proj), torch.Tensor([1, 2]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_fresh(self):
        self.assertEqual(len(set(i for i, _, _ in fresh())), 24)
        self.assertGreater(min(i for i, _, _ in fresh()), 311)
        data = json.loads((OUT / "direct_change.json").read_text())["cases"]
        self.assertEqual(data["fresh"]["truth"], data["shift"]["truth"])
        self.assertEqual(len(data["fresh"]["truth"]), 48)
