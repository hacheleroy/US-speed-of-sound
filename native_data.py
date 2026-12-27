"""Fetch RF and acquisition parameters from public Open-H-RF HDF5 objects."""

from pathlib import Path
import h5py, hdf5plugin
import numpy as np
from unc_maps import Ranges, FILES, HOLDOUT
import sys

ROOT = "https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/"
DIR = Path("native")
EXTERNAL = {
    "SATS": (
        "stanford-murine/data/SoSExperiments/august13_2020/L12_3v/ATS_phantom/no_layers/DATA_Tracks_20200813_162212.hdf5",
        965148672,
    ),
    "S4": (
        "stanford-murine/data/SoSExperiments/august13_2020/L12_3v/no_layers/phantom4/DATA_Tracks_20200813_142552.hdf5",
        1365835776,
    ),
    "S5": (
        "stanford-murine/data/SoSExperiments/august13_2020/L12_3v/no_layers/phantom5/DATA_Tracks_20200813_141814.hdf5",
        1320812544,
    ),
    **{
        f"W{k}": (
            f"waterloo-muscle/data/Acq_p{k}_Calf_left_calf_lateral_longitudinal_relaxed_minimal.hdf5",
            size,
        )
        for k, size in [(10, 464125952), (13, 488701952), (15, 483131392)]
    },
}


class Cache(Ranges):
    def __init__(self, key):
        self.pos = 0
        self.cache = {}
        path, self.size = EXTERNAL[key]
        self.url = ROOT + path
        self.folder = DIR / key
        self.folder.mkdir(exist_ok=True, parents=True)
        for f in self.folder.glob("*.dat"):
            start = int(f.stem)
            self.cache[start, start + f.stat().st_size] = f.read_bytes()

    def readinto(self, b):
        n = super().readinto(b)
        for (start, end), v in self.cache.items():
            f = self.folder / f"{start}.dat"
            if not f.exists():
                f.write_bytes(v)
        return n


def fetch(key):
    r = Cache(key)
    with h5py.File(r) as f:
        name = "track_2" if key.startswith("S") else "track_0"
        t = f["tracks/" + name]
        a = t["data/raw_data"]
        first = a.id.get_chunk_info_by_coord((0, 0, 0, 0, 0))
        last = a.id.get_chunk_info_by_coord((0, a.shape[1] - 1, 0, 0, 0))
        lo = first.byte_offset
        hi = last.byte_offset + last.size
        print(key, lo, hi, flush=True)
        assert 0 < hi - lo < 120000000
        r.seek(lo)
        r.read(hi - lo)
        assert a[0].ndim == 4


UNC = ["1001", "1025", "1051", "1082", "122", "145", "169", "189"]


def acquire(key):
    DIR.mkdir(exist_ok=True)
    if key in EXTERNAL:
        fetch(key)
    else:
        import urllib.request

        file = DIR / (key + ".h5")
        if not file.exists() or file.stat().st_size != {**FILES, **HOLDOUT}[key]:
            urllib.request.urlretrieve(Ranges(key).url, file)
        assert file.stat().st_size == {**FILES, **HOLDOUT}[key]


if __name__ == "__main__":
    for key in UNC + list(EXTERNAL):
        acquire(key)
