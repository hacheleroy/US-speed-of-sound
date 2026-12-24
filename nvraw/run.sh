#!/usr/bin/env bash
# Run from the repository root with a dedicated scratch directory.
set -euo pipefail
cache="${1:-../nvraw-cache}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
python -m nvraw.data "$cache" pilot
OMP_NUM_THREADS=5 python -m nvraw.focus "$cache"
python -m nvraw.data "$cache" all
python -m nvraw.inverse "$cache" wide pilot
python -m nvraw.inverse "$cache" wide main
python -m nvraw.metrics "$cache"
python -m nvraw.point "$cache"
python -m nvraw.flow "$cache"
python -m nvraw.inverse "$cache" narrow test
python -m nvraw.evaluate "$cache"
python -m nvraw.diagnostics "$cache"
python -m nvraw.example "$cache" --export
