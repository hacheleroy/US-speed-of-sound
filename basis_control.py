"""Use the fitted output modes to restrict candidates before propagation."""

import json
import numpy as np
from inverse_basis import OUT, means, project, maps, observe, banks


def main():
    report = json.loads((OUT / "risk.json").read_text())
    g = np.random.default_rng(81)
    n = 96
    truth = np.vstack([maps(g, n), maps(g, n, True)])
    y = observe(g, truth)
    bank = banks(g)
    out = {}
    for r in (2, 4):
        estimates = {}
        for name in ["pca", "modes"]:
            q = np.array(report[name])
            estimates[name] = means(y, [(project(v, q, r), s) for v, s in bank])
        for label, j in zip(
            ["Inclusions", "Interfaces"], [slice(0, n), slice(n, None)]
        ):
            ix = np.random.default_rng(192).integers(n, size=(4000, n))
            row = {}
            boot = {}
            for name, a in estimates.items():
                u, v = a[:, j]
                loss = np.mean(((u + v) / 2 - truth[j]) ** 2, axis=1)
                row[name] = dict(
                    rmse=float(np.sqrt(loss.mean())),
                    replica=float(np.sqrt(np.mean((u - v) ** 2))),
                )
                boot[name] = np.sqrt(loss[ix].mean(1))
            row["delta_95"] = np.quantile(
                boot["modes"] - boot["pca"], [0.025, 0.975]
            ).tolist()
            out[f"{label}_{r}"] = row
            print(label, r, row, flush=True)
    (OUT / "restricted.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
