"""Reproduce the phase input and the CPU IQ pilot with full data for the new cases."""

import sys, tempfile, ctypes as ct, subprocess
from pathlib import Path
import numpy as np
import torch
from nvraw.data import ROWS as original, TX
from nvraw.inverse import extract
from nvraw.focus import load
from .data import ROWS


def run(folder):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        so = Path(temp) / "blocks.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-ffast-math",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("blocks.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        op = ct.CDLL(str(so)).accumulate
        op.argtypes = [ct.c_void_p, ct.c_float, ct.c_float, ct.c_void_p, ct.c_void_p]
        op.restype = None
        for k, v in ROWS.items():
            original[k] = dict(v)
            extract(folder, k, "wide")
            out = folder / f"raw{k}.npz"
            if out.exists():
                continue
            original[k]["split"] = "pilot"
            iq, y, t = load(folder, k, True)
            assert iq.flags.c_contiguous and iq.dtype == np.complex64
            keep = np.isin(np.arange(180), TX).astype("i")
            raw = np.zeros((2, 4, 32, 32, 65), np.complex128)
            op(iq.ctypes.data, t, 1540, keep.ctypes.data, raw.ctypes.data)
            g = raw[..., :64].reshape(2, 4, 32, 32, 8, 8)
            g += np.tril(g, -1).swapaxes(-1, -2).conj()
            cnt = raw[..., 64].real
            np.savez(
                out,
                g=(g / np.maximum(cnt[..., None, None], 1)).astype("complex64"),
                cnt=cnt,
            )
            del iq


if __name__ == "__main__":
    run(Path(sys.argv[1]))
