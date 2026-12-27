"""Get only Open-H-RF UNC-liver speed references, using HDF5 byte ranges."""

import io, urllib.request
from pathlib import Path
import h5py, hdf5plugin, numpy as np
from concurrent.futures import ProcessPoolExecutor

FILES = {
    "1001": 106561536,
    "1025": 105775104,
    "1051": 106364928,
    "1082": 105709568,
    "1108": 106954752,
    "1129": 107347968,
    "1152": 105644032,
    "1175": 106758144,
    "1205": 105840640,
    "1232": 106496000,
    "1260": 106299392,
    "1284": 106430464,
}


HOLDOUT = {
    "122": 106168320,
    "145": 107544576,
    "169": 107610112,
    "189": 105906176,
    "206": 105578496,
    "228": 106364928,
    "246": 106561536,
    "266": 106102784,
    "287": 106561536,
    "306": 105447424,
    "325": 107151360,
    "344": 107282432,
}


class Ranges(io.RawIOBase):
    def __init__(self, name):
        self.pos = 0
        self.size = {**FILES, **HOLDOUT}[name]
        self.url = (
            "https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/unc-liver/data/fullwave_abdominal_wall_"
            + ("20240716_1_500_" if name in HOLDOUT else "")
            + name
            + "_reg.hdf5"
        )
        self.cache = {}

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.size][whence] + n
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        start = self.pos
        stop = min(self.size, start + len(b))
        if stop <= start:
            return 0
        for a, z in self.cache:
            if a <= start and stop <= z:
                b[: stop - start] = self.cache[a, z][start - a : stop - a]
                self.pos = stop
                return stop - start
        end = min(self.size, max(stop, start + 1048576))
        for i in range(3):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(
                        self.url, headers={"Range": f"bytes={start}-{end-1}"}
                    ),
                    timeout=90,
                ) as res:
                    if (
                        res.headers.get("Content-Range")
                        != f"bytes {start}-{end-1}/{self.size}"
                    ):
                        raise ValueError("invalid range")
                    data = res.read(end - start)
                    if len(data) != end - start:
                        raise IOError("short read")
                    self.cache[start, end] = data
                break
            except OSError:
                if i == 2:
                    raise
        return self.readinto(b)


def get(name):
    file = Path("unc_cache") / (name + ".npy")
    if not file.exists():
        r = Ranges(name)
        with h5py.File(r) as f:
            v = f["tracks/track_0/data/sos_map/values"][0]
            assert v.shape == (640, 128) and np.isfinite(v).all()
            print(name, v.min(), v.max(), list(r.cache), flush=True)
            np.save(file, v)


if __name__ == "__main__":
    Path("unc_cache").mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(get, [*FILES, *HOLDOUT]))
