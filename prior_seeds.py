"""Vary optimization and flow initialization with paired latent draws and fixed echoes."""

import sys, json
import numpy as np
from map_flow import (
    train,
    maps,
    boundaries,
    data,
    generate,
    infer,
    POWERS,
    FAMILIES,
    OUT,
)


def run(seed):
    g = np.random.default_rng(3434)
    training = np.vstack([maps(g, 16384), boundaries(g, 16384)])
    model = train(training, seed)
    truth, y, draws = data()
    reps = [infer(generate(model, g.normal(size=(len(v), 5))), s, y) for v, s in draws]
    result = {}
    for i, name in enumerate(FAMILIES):
        sl = slice(96 * i, 96 * (i + 1))
        result[name] = {
            p: float(
                np.sqrt(
                    (
                        (np.mean([r[p][0][sl] for r in reps], axis=0) - truth[sl]) ** 2
                    ).mean()
                )
            )
            for p in POWERS
        }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    run(int(sys.argv[1]))
