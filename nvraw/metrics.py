"""Metrics over complete maps. A resampling unit is one simulated phantom."""

from pathlib import Path
import sys
import hashlib
import json
import numpy as np
from .data import OUT, ROWS


def keys(split):
    return [k for k, r in ROWS.items() if r["split"] == split]


def read(folder, mode, split):
    records = []
    for key in keys(split):
        with np.load(folder / f"phase-{mode}-{key}.npz") as row:
            records.append(dict(row))
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def describe(ref, pred):
    err = np.asarray(pred, dtype=float) - ref
    bias = err.mean((1, 2), keepdims=True)
    return dict(
        rmse=float(np.sqrt(np.mean(err**2))),
        mae=float(np.mean(abs(err))),
        bias=float(bias.mean()),
        centered_rmse=float(np.sqrt(np.mean((err - bias) ** 2))),
        mean_speed_rmse=float(np.sqrt(np.mean(bias**2))),
        per_map_rmse=np.sqrt(np.mean(err**2, (1, 2))).tolist(),
    )


def paired(a, b):
    # Change in pooled RMSE, first method minus second.
    a, b = [np.square(r["per_map_rmse"]) for r in (a, b)]
    draw = np.random.default_rng(433).integers(len(a), size=(5000, len(a)))
    delta = np.sqrt(a[draw].mean(1)) - np.sqrt(b[draw].mean(1))
    return dict(
        delta=float(np.sqrt(a.mean()) - np.sqrt(b.mean())),
        interval95=np.quantile(delta, [0.025, 0.975]).tolist(),
        wins=int((a < b).sum()),
    )


def write(name, obj):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def deterministic(d):
    ref = d["target"]
    result = {
        k: describe(ref, v)
        for k, v in [("Fixed", 1540.0), ("Bulk", d["bulk"][:, None, None]), ("Spatial", d["field"])]
    }
    result["spatial_minus_bulk"] = paired(result["Spatial"], result["Bulk"])
    result["phase_loss"] = {"initial": float(d["before"].mean()), "final": float(d["after"].mean())}
    return result


def main(folder):
    maps = set()
    rows = {}
    for split in ("pilot", "train", "cal", "test"):
        d = read(folder, "wide", split)
        for c in d["target"]:
            digest = hashlib.sha256(c.tobytes()).hexdigest()
            if digest in maps:
                raise ValueError("Duplicate target")
            maps.add(digest)
        rows[split] = dict(ids=keys(split), **deterministic(d))
        if split == "pilot":
            rows[split]["RxSweep"] = describe(d["target"], d["rx"][:, None, None])
        print(
            split,
            [
                (k, round(v["rmse"], 3))
                for k, v in rows[split].items()
                if isinstance(v, dict) and "rmse" in v
            ],
            rows[split]["phase_loss"],
        )
    write("autofocus.json", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
