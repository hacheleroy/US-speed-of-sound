import json, unittest
import numpy as np
from speed_likelihood import Density, HIDDEN
from map_posterior import OUT, Posterior, expansion, errors


class Maps(unittest.TestCase):
    def test_gaussian_and_mask(self):
        r = np.random.default_rng(75)
        x = r.normal(size=(2, 4, 8, 12)) + 1j * r.normal(size=(2, 4, 8, 12))
        op = Density(np.zeros(768), r.normal(size=(3, 768)) * 0.05, np.eye(768))
        z = r.normal(size=(6, 3))
        m, score = op.score(x)
        mean, _, nll = Posterior(op, z, 1).infer(x, predict=True)
        np.testing.assert_allclose(mean, m, atol=1e-10)
        np.testing.assert_allclose(nll, score["nll"], atol=1e-10)
        model = Posterior(op, z, 0.5)
        mu, s, n = model.infer(x, draws=16000, predict=True)
        np.testing.assert_allclose(s.mean(1), mu, atol=0.03)
        x[:, HIDDEN] += 10
        mu2, s2, n2 = model.infer(x, draws=16000, predict=True)
        np.testing.assert_array_equal(s, s2)
        np.testing.assert_array_equal(mu, mu2)
        self.assertTrue((n2 > n).all())

    def test_grouping(self):
        v = np.tile([0.0, 30.0, 70.0, 0.0], (64, 1))
        v[::2, 0] = 60 + np.arange(32)
        self.assertEqual(expansion(v), 29)

    def test_replication(self):
        old = json.loads((OUT / "array_forward.json").read_text())["sim"]
        new = json.loads((OUT / "map_posterior.json").read_text())
        for name, row in old.items():
            for k in ["rmse", "masked"]:
                np.testing.assert_allclose(
                    new["1.0"]["sim"][name][k],
                    row["scores"]["Conditioned"][k],
                    atol=1e-9,
                )
        for obj in new.values():
            pad = expansion(np.array(obj["calibration"]))
            self.assertEqual(pad, obj["expansion"])
            for row in obj["sim"].values():
                miss = errors(np.array(row["intervals"]))
                self.assertEqual(row["covered"], (miss == 0).sum())
                self.assertEqual(row["expanded"], (miss <= pad).sum())
