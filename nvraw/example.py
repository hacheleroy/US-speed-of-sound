"""Export trained parameters or reproduce the first held-out case from IQ."""

from pathlib import Path
import sys
import numpy as np
import torch
from .data import OUT, ROWS, fetch
from .inverse import extract
from .metrics import keys
from .point import Correction, inputs, predict
from .flow import Velocity, sample


def export(folder):
    params = torch.load(folder / "point.pt", weights_only=True)
    flow, scale = torch.load(folder / "flow.pt", weights_only=True)
    tensors = {
        f"{name}.{k}": v.numpy()
        for name, model in [("point", params), ("flow", flow)]
        for k, v in model.items()
    }
    np.savez_compressed(OUT / "weights.npz", scale=scale.numpy(), **tensors)


def restore(model, name, data):
    state = {k: torch.from_numpy(data[f"{name}.{k}"]) for k in model.state_dict()}
    model.load_state_dict(state)
    return model.eval()


def main(folder):
    torch.set_num_threads(2)
    key = keys("test")[0]
    fetch(folder, key)
    extract(folder, key, "wide")
    with np.load(folder / f"phase-wide-{key}.npz") as raw:
        data = {k: raw[k][None] for k in ["cf", "bulk", "field", "before"]}
        target = raw["target"]
    n = inputs(data).shape[1]
    with np.load(OUT / "weights.npz") as weights:
        model = restore(Correction(n), "point", weights)
        flow = restore(Velocity(n), "flow", weights)
        scale = torch.from_numpy(weights["scale"])
    mean = predict(model, data)[0]
    draws = sample(flow, scale, data, 124)[0]
    print(ROWS[key]["path"])
    for name, field in [("CNN", mean), ("Flow", draws.mean(0))]:
        print(f"{name} RMSE {np.mean((field-target)**2)**.5:.4f} m/s")
    np.savez(folder / "example.npz", reference=target, cnn=mean, draws=draws)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--export" in sys.argv:
        export(folder)
    else:
        main(folder)
