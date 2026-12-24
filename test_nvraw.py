import unittest
import numpy as np
import torch

from nvraw.data import ROWS, TX
from nvraw.focus import E, travel
from nvraw.inverse import pairs, path_matrix, APERTURES
from nvraw.metrics import describe, keys, paired
from nvraw.point import inputs
from nvraw.flow import spectral, cosine, crps
from nvraw.evaluate import interval


class Checks(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual([len(keys(k)) for k in ("pilot", "train", "cal", "test")], [5, 80, 20, 24])
        self.assertEqual(len(set(r["sha256"] for r in ROWS.values())), 129)
        for r in ROWS.values():
            self.assertEqual("validation" in r["path"], r["split"] == "test")

    def test_ray(self):
        x = np.array([0.0, -7.0])
        z = np.array([12.0, 19.0])
        time = travel(x, z, 1500.0)
        np.testing.assert_allclose(time, travel(x, z, np.full((32, 32), 1500.0)), rtol=1.0e-5)
        a = path_matrix(x, z, np.broadcast_to(E, (2, 180)))
        np.testing.assert_allclose(a.sum(1).numpy().reshape(2, 180) / 1.5, time, rtol=2.0e-6)

    def test_midpoints(self):
        for width in APERTURES.values():
            _, _, _, _, tx, rx = pairs(width)
            mids = TX[tx.numpy()] + rx.numpy()
            np.testing.assert_array_equal(mids[:, 0], mids[:, 1])

    def test_centered(self):
        y = np.arange(8).reshape(2, 2, 2)
        a = describe(y, y + 3)
        self.assertEqual(a["centered_rmse"], 0.0)
        self.assertEqual(paired(a, describe(y, y))["delta"], 3.0)

    def test_no_target_in_features(self):
        d = dict(
            cf=np.zeros((2, 12, 32, 32)),
            bulk=np.array([1450.0, 1500.0]),
            field=np.full((2, 32, 32), 1500.0),
            before=np.ones(2),
        )
        x = inputs(d)
        d["target"] = np.full((2, 32, 32), np.nan)
        torch.testing.assert_close(x, inputs(d))

    def test_spectrum(self):
        x = torch.randn(2, 1, 32, 32)
        scale = torch.rand(32, 32) + 1.0
        torch.testing.assert_close(spectral(spectral(x, scale), 1 / scale), x, atol=5.0e-6, rtol=1.0e-5)

    def test_ensemble(self):
        y = np.zeros((1, 32, 32))
        draws = np.stack([y - 1, y + 1], axis=1)
        self.assertAlmostEqual(crps(y, draws), 0.5)
        self.assertEqual(interval(y, y - 1, y + 1)["coverage"], 1.0)
