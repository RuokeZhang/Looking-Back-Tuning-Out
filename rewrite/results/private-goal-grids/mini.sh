#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:20:00
#SBATCH -J mini-her
#SBATCH -o mini-%j.log
set -eu
export UV_CACHE_DIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
uv venv --python 3.12 --allow-existing mini-env
uv pip install --python mini-env/bin/python3 minigrid==3.0.0
mini-env/bin/python3 -u mini.py
env/bin/python3 -u grid.py --mini
