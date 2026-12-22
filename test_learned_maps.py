import unittest

import numpy as np
from scipy.linalg import orth

from learned_maps import N, SIGMA, WINDOW, inclusions, null_component, patches
from tomography import geometry


class MapTests(unittest.TestCase):
    def test_patch_centres_and_batch_isolation(self):
        maps = np.arange(2*N*N).reshape(2, -1)
        p = patches(maps)
        np.testing.assert_allclose(p[:, WINDOW**2//2]*SIGMA, maps.ravel())
        np.testing.assert_array_equal(p[N*N:], patches(maps[1:]))

    def test_delay_preservation_and_idempotence(self):
        a = geometry(6, 6, 1., 1, n=8)
        basis = orth(a.T)
        x = np.random.default_rng(42).normal(size=(3, 64))
        projected = null_component(x, basis)
        np.testing.assert_allclose(projected@a.T, 0, atol=1e-12)
        np.testing.assert_allclose(null_component(projected, basis), projected, atol=1e-12)
        np.testing.assert_allclose(null_component(a, basis), 0, atol=1e-12)

    def test_split_reproducibility(self):
        train = inclusions(np.random.default_rng(7100), 4)
        repeat = inclusions(np.random.default_rng(7100), 4)
        test = inclusions(np.random.default_rng(7101), 4)
        np.testing.assert_array_equal(train, repeat)
        self.assertEqual(len(np.unique(np.vstack([train, test]), axis=0)), 8)
