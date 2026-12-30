import unittest, json
import numpy as np
from types import SimpleNamespace
from paired_posterior import OUT, conditional, joint, draw
from channel_response import HIDDEN


class TestPairs(unittest.TestCase):
    def test_joint_block_covariance(self):
        rng = np.random.default_rng(76)
        B = rng.normal(size=(2, 7))
        C = np.diag(np.arange(1, 8))
        P = np.diag([0.25, 0.13])
        rho = 0.81
        x, y = rng.normal(size=(2, 7))
        _, mid, cm = conditional((x + y) / 2, B, C * (1 + rho) / 2, np.eye(2))
        _, diff, cd = conditional(y - x, B, 2 * (1 - rho) * C, P)
        A = np.block([[B.T, -B.T / 2], [B.T, B.T / 2]])
        V = np.block([[C, rho * C], [rho * C, C]])
        prior = np.diag([1, 1, 0.25, 0.13])
        K = prior @ A.T @ np.linalg.inv(A @ prior @ A.T + V)
        np.testing.assert_allclose(np.r_[mid, diff], K @ np.r_[x, y])
        np.testing.assert_allclose(
            np.block([[cm, np.zeros_like(cm)], [np.zeros_like(cm), cd]]),
            prior - K @ A @ prior,
            atol=1e-10,
        )

    def test_delay_and_mask(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=(2, 2, 4, 8, 12)) + 1j * rng.normal(size=(2, 2, 4, 8, 12))
        op = SimpleNamespace(
            m=np.zeros(768), b=rng.normal(size=(2, 768)) * 0.05, c=np.eye(768)
        )
        law = joint(op, x, np.eye(2), 0.7)
        x[:, :, HIDDEN] += 25
        reverse = joint(op, x[::-1], np.eye(2), 0.7)
        np.testing.assert_allclose(law[0], reverse[0])
        np.testing.assert_allclose(law[3], -reverse[3])
        a, b = draw(law, 3, 15000)
        np.testing.assert_allclose(
            (b - a).mean(1), np.einsum("nt,ntd->nd", law[0], law[3]), atol=0.025
        )

    def test_scores(self):
        obj = json.loads((OUT / "paired_posterior.json").read_text())
        ref = json.loads((OUT / "map_posterior.json").read_text())["0.5"]["sim"]
        for name in ref:
            a = np.array(obj["cases"][name]["Product"]["intervals"])
            # Compare empirical coverage to the archived full-wave run.
            # Floating-point changes in the solver can move individual quantiles.
            old = np.array(ref[name]["intervals"])
            self.assertEqual(
                ((a[:, 0] <= 60) & (60 <= a[:, 2])).sum(),
                ((old[:, 0] <= 60) & (60 <= old[:, 2])).sum(),
            )
            for tag, v in obj["cases"][name].items():
                lo, mu, hi, crps = np.array(v["intervals"]).T
                self.assertAlmostEqual(crps.mean(), v["crps"])
                self.assertAlmostEqual(np.sqrt(np.mean((mu - 60) ** 2)), v["rmse"])
                self.assertAlmostEqual(np.mean(hi - lo), v["width"])
