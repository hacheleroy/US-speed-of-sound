from channel_response import HIDDEN
import unittest, json
import numpy as np
from types import SimpleNamespace
from conditional_error import (
    OUT,
    scenarios,
    operator_parts,
    reduce_rf,
    inverse,
    pad,
    D,
)


class TestError(unittest.TestCase):
    def test_orthogonal(self):
        r = np.random.default_rng(77)
        op = SimpleNamespace(
            m=np.zeros(768), c=np.eye(768), b=r.normal(size=(4, 768)) * 0.05
        )
        L, Q, A = operator_parts(op)
        np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-10)
        np.testing.assert_allclose(A @ Q.T, op.b[:, :D], atol=1e-10)
        x = r.normal(size=(2, 2, 4, 8, 12)) + 1j * r.normal(size=(2, 2, 4, 8, 12))
        args = dict(
            shape=np.eye(4), constant=1.0, scale=1.0, center=0.0, slope=0.0, gain=0.9
        )
        law = inverse(op, x, np.eye(4), args, False)
        x[:, :, HIDDEN] += 200.0
        alt = inverse(op, x[::-1], np.eye(4), args, True)
        np.testing.assert_allclose(law[0], alt[0])
        np.testing.assert_allclose(law[1], -alt[1])
        np.testing.assert_allclose(law[2], alt[2])
        self.assertGreater(np.linalg.eigvalsh(law[2]).min(), 0)

    def test_split(self):
        rows = list(scenarios())
        self.assertEqual(len({r[1] for r in rows}), 76)
        self.assertEqual(
            [sum(r[0] == s for r in rows) for s in ["train", "cal", "test"]],
            [48, 16, 12],
        )
        self.assertTrue(all((n == "Unseen") == (s == "test") for s, i, n, j, a in rows))
        self.assertTrue(all((j >= 8) == (s == "test") for s, i, n, j, a in rows))

    def test_grouped_calibration(self):
        obj = json.loads((OUT / "conditional_error.json").read_text())
        cal = obj["cases"]["Calibration"]
        for k, r in cal["methods"].items():
            self.assertAlmostEqual(
                pad(np.array(r["intervals"]), np.array(cal["truth"])), obj["padding"][k]
            )
            for v in obj["cases"].values():
                row = v["methods"][k]
                self.assertAlmostEqual(
                    row["expanded_width"], row["width"] + 2 * obj["padding"][k]
                )
