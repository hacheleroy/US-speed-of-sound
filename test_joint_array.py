import unittest, json
import numpy as np
import torch
from joint_array import posterior, OUT, local, ROI, STEP, maps


class TestJointArray(unittest.TestCase):
    def test_posterior(self):
        torch.manual_seed(74)
        b = torch.randn((2, 3, 9), dtype=torch.double, requires_grad=True)
        a = torch.randn((9, 9), dtype=torch.double)
        c = a.T @ a + torch.eye(9, dtype=torch.double)
        x = torch.randn((2, 5, 9), dtype=torch.double)
        y = posterior(x, b, torch.linalg.inv(c))
        direct = x @ torch.linalg.solve(
            c + b.transpose(-1, -2) @ b, b.transpose(-1, -2)
        )
        torch.testing.assert_close(y, direct)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda z: posterior(x, z, torch.linalg.inv(c)), (b,)
            )
        )

    def test_local_support(self):
        x, z, _ = maps(STEP, 75200)
        sites = []
        for i in range(14):
            a = local(x, z, i)
            self.assertEqual(a.max(), a[ROI].max())
            self.assertLessEqual(a.max(), 30)
            sites.append(a[ROI].argmax())
        self.assertFalse(set(sites[:8]) & set(sites[8:]))

    def test_forward_replication(self):
        a = json.loads((OUT / "array_forward.json").read_text())["sim"]
        b = json.loads((OUT / "joint_array.json").read_text())["rows"]
        for name in a:
            for k in ["rmse", "forward", "masked"]:
                np.testing.assert_allclose(
                    a[name]["scores"]["Conditioned"][k],
                    b[name]["Forward"][k],
                    atol=1.0e-9,
                )
            for tag in b[name]:
                self.assertEqual(len(b[name][tag]["local_map"]), 12)
