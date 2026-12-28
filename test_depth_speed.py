import unittest
import numpy as np
from depth_speed import TRAIN, TEST, BASE, screen, predictor, split, curves, scan


class ReceiverTest(unittest.TestCase):
    def test_projection(self):
        g = np.random.default_rng(42)
        z = g.normal(size=(8, 96)) + 1j * g.normal(size=(8, 96))
        W = predictor(z, np.ones(8) / 8, 1.0)
        self.assertTrue(np.allclose(W[16:, :16], 0))
        v = split(W, z[0])
        self.assertAlmostEqual(
            v["scrambled"],
            v["same"]
            + sum(
                abs(((W * z[0, TRAIN]).reshape(48, 3, 8, 2).sum((1, 3)))[i, j]) ** 2
                for i in range(48)
                for j in range(8)
                if i // 2 % 8 != j
            )
            / sum(abs(z[0, TEST]) ** 2),
        )
        self.assertAlmostEqual(
            split(W * (TRAIN[None, :] // 4 == TEST[:, None] // 4), z[0])["other"], 1.0
        )

    def test_screen(self):
        t = dict(
            tx=np.zeros((4, 2)),
            rx=np.column_stack([np.linspace(-0.005, 0.005, 8), np.zeros(8)]),
            freq=np.array([4, 5, 6]) * 1e6,
            normal=np.array([0.0, 1.0]),
            center=np.zeros(2),
            depth=0.012,
            ang=np.deg2rad([-2, 0, -1, 1]),
        )
        rot = screen(t)
        np.testing.assert_allclose(rot[BASE], 1)
        np.testing.assert_allclose(abs(rot), 1)
        # Exact identity predictor linking corresponding entries.
        v = curves(np.eye(48), np.ones(96), rot)
        self.assertEqual(scan(v)["speed"], [1500.0, 1540.0, 1580.0])
        v[:, 1] = v[:, 1, ::-1]
        self.assertEqual(scan(v)["speed"], [1500.0, 1540.0, 1580.0])
