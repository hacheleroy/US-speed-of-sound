"""Reproducible partial reads of NVIDIA Open-H-RF, CC BY 4.0."""

import hashlib
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

import numpy as np

REV = "385b5b783dbbbff87dcc12c7af7a025ae39b5cd1"
BASE = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/{REV}/"
ROWS = json.loads(Path(__file__).with_name("manifest.json").read_text())
OUT = Path("results/nvraw")
TX = np.r_[35:45, 85:95, 135:145]
# Upper bounds for the HDF5 chunks, checked against the actual index on read.
SPANS = [(0, 131072)] + [(lo, lo + 13000000) for lo in (45088768, 109314048, 173539328)]


def get(job):
    folder, key, lo, hi = job
    r = ROWS[key]
    path = folder / f"{key}_{lo}_{hi}.part"
    if path.exists() and path.stat().st_size == hi - lo:
        return
    for attempt in range(4):
        try:
            req = Request(BASE + r["path"], headers={"Range": f"bytes={lo}-{hi-1}"})
            with urlopen(req, timeout=100) as stream:
                if stream.headers["Content-Range"] != f'bytes {lo}-{hi-1}/{r["size"]}':
                    raise ValueError("Wrong response range")
                data = stream.read()
            if len(data) != hi - lo:
                raise ValueError("short read")
            path.write_bytes(data)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def spans(key):
    n = ROWS[key]["size"]
    if ROWS[key]["split"] == "pilot":
        return [(i, min(i + 24 * 1024**2, n)) for i in range(0, n, 24 * 1024**2)]
    return SPANS


def pack(folder, key):
    path = folder / f"{key}.h5"
    with path.open("wb") as f:
        f.truncate(ROWS[key]["size"])
        for lo, hi in spans(key):
            f.seek(lo)
            f.write((folder / f"{key}_{lo}_{hi}.part").read_bytes())
    validate(path, key)
    path.with_suffix(".ok").touch()
    for lo, hi in spans(key):
        (folder / f"{key}_{lo}_{hi}.part").unlink()


def validate(path, key):
    import h5py, hdf5plugin

    if ROWS[key]["split"] == "pilot":
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == ROWS[key]["sha256"]
    with h5py.File(path) as f:
        d = f["tracks/track_0/data/raw_data"]
        assert d.shape == (1, 180, 1024, 180, 2) and d.chunks == (1, 5, 1024, 180, 2)
        if ROWS[key]["split"] != "pilot":
            for tx in TX[::5]:
                info = d.id.get_chunk_info(int(tx // 5))
                assert any(
                    lo <= info.byte_offset and info.byte_offset + info.size <= hi for lo, hi in SPANS
                ), info
        assert np.isfinite(f["tracks/track_0/data/sos_map/values"][0]).all()


def fetch(folder, split):
    folder.mkdir(exist_ok=True, parents=True)
    jobs = []
    for key, r in ROWS.items():
        if split not in ("all", r["split"], key) or (folder / f"{key}.ok").exists():
            continue
        jobs.extend((folder, key, lo, hi) for lo, hi in spans(key))
    counts = {}
    with ThreadPoolExecutor(9) as pool:
        pending = {pool.submit(get, job): job for job in jobs}
        for future in as_completed(pending):
            key = pending[future][1]
            try:
                future.result()
                counts[key] = counts.get(key, 0) + 1
                if counts[key] == len(spans(key)):
                    pack(folder, key)
                    print(key, "ok", flush=True)
            except Exception as exc:
                print(key, "error", repr(exc), flush=True)
    if any(not (folder / f"{j[1]}.ok").exists() for j in jobs):
        raise RuntimeError("Incomplete cache. Retry the same command.")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]), sys.argv[2])
