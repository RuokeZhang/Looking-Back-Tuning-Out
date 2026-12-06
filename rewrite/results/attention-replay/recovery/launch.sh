#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/jax-cache"
export MPLBACKEND=Agg
trap 'touch FAILED' ERR
.venv/bin/python3 -u run.py --seed 81093 --seeds 1 --phase-size 1 --prefix-steps 20000 --timesteps 40000 --output-dir smoke
.venv/bin/python3 -u run.py --seed 2026120500 --seeds 32 --phase-size 4 --prefix-steps 5000000 --timesteps 10000000 --output-dir production
