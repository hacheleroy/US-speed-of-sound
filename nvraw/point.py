"""Neural point prediction conditioned on the IQ autofocus features."""

from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .metrics import read, describe, paired, write


def inputs(data):
    # All features at inference depend only on the IQ data and geometry.
    a = data["cf"]
    depth, side = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32), indexing="ij")
    bulk = data["bulk"][:, None, None]
    extra = np.stack(
        np.broadcast_arrays(
            (bulk - 1480) / 80,
            (data["field"] - bulk) / 6,
            depth,
            abs(side),
            np.log(data["before"][:, None, None] + 0.001) / 3,
        ),
        axis=1,
    )
    return torch.tensor(np.concatenate([a, extra], axis=1), dtype=torch.float32)


def target(data):
    return torch.tensor((data["target"] - data["bulk"][:, None, None]) / 20, dtype=torch.float32)[
        :, None
    ]


class Correction(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(n, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, dilation=1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(16, 1, 1)
        self.global_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        f = self.local(x)
        return self.head(f) + self.global_head(f)


def train(d):
    torch.manual_seed(117)
    x = inputs(d)
    y = target(d)
    model = Correction(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for epoch in range(32):
        if epoch == 24:
            opt.param_groups[0]["lr"] = 0.0006
        for i in torch.randperm(len(x)).split(10):
            u, v = x[i], y[i]
            if torch.rand(()) < 0.5:
                u, v = u.flip(-1), v.flip(-1)
            loss = (model(u) - v).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, d):
    return d["bulk"][:, None, None] + 20 * model(inputs(d))[:, 0].numpy()


def main(folder):
    torch.set_num_threads(2)
    model = train(read(folder, "wide", "train"))
    torch.save(model.state_dict(), folder / "point.pt")
    d = read(folder, "wide", "test")
    row = describe(d["target"], predict(model, d))
    row["parameters"] = sum(p.numel() for p in model.parameters())
    row["point_minus_bulk"] = paired(row, describe(d["target"], d["bulk"][:, None, None]))
    write("point.json", row)
    print(row)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
