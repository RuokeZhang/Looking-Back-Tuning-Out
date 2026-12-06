#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:05:00
#SBATCH -J cook-fit
#SBATCH -o cook-%j.log
set -eu
export UV_CACHE_DIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
test -s deliveries.json && env/bin/python3 -u train.py
