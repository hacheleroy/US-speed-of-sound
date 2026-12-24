#!/bin/bash
# Run from the repository root with a dedicated full-file cache.
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m aperture.data "$1"
python -m aperture.focus "$1"
python -m aperture.prepare "$1"
python -m aperture.study "$1"
python -m aperture.generate "$1"
python -m aperture.active "$1"
python -m aperture.plots "$1"
