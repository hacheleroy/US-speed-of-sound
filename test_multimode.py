import unittest
import numpy as np
from scipy.special import softmax

import multimode as m


class TestMultimode(unittest.TestCase):
    def test_geometry_and_sufficient_statistic(self):
        for d in (3, 6):
            spec = m.setup(d)
            s, prior, r, h, v = spec
            a = m.geometry(4, 4, 1., 1, n=8)
            np.testing.assert_allclose(a@h, 0, atol=1e-12)
            self.assertEqual(np.linalg.matrix_rank(r), d)
            y, _ = m.simulate(spec, 12, np.random.default_rng(42))
            logits = prior + (y@r)@s.T - .5*np.sum((s@r.T)**2, axis=1)
            np.testing.assert_allclose(m.posterior(spec, y), softmax(logits, axis=1))

    def test_single_mode(self):
        spec = m.setup(3)
        p = np.eye(8)
        mu, cov = m.moments(spec, p)
        np.testing.assert_allclose(mu, m.SCALE*spec[0])
        np.testing.assert_allclose(cov, np.broadcast_to(np.eye(3), cov.shape))

    def test_reference_score(self):
        rng = np.random.default_rng(765)
        spec = m.setup(3)
        y, z = m.simulate(spec, 48, rng)
        p = m.posterior(spec, y)
        draws = m.reference(spec, p, 128, rng)
        exact, _ = m.score(spec, p, draws, z)
        biased, _ = m.score(spec, p, draws+2, z)
        self.assertLess(abs(exact["mmd2"]), .004)
        self.assertGreater(biased["mmd2"], .05)

    def test_sampler_paths(self):
        # A known endpoint supplies the exact velocity for each input pair.
        noise = np.ones((2, 4, 3))
        y = np.zeros((2, 16))
        class Oracle:
            def predict(self, x):
                t = (x[:, -1:]+1)/2
                return m.interpolate(3*np.ones((len(x), 3)), np.ones((len(x), 3)), t, kind)[1]
        for kind in ["Flow", "Diffusion"]:
            np.testing.assert_allclose(m.sample(Oracle(), kind, y, noise, 16), 3)
