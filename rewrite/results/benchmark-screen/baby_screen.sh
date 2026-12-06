#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200-mig
#SBATCH --qos=debug
#SBATCH --gpus=1
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 00:08:00
#SBATCH -J baby-check
#SBATCH -o baby-%j.log
set -eo pipefail
ulimit -c 0
export OPENBLAS_NUM_THREADS=1; mini-env/bin/python3 -u baby_screen.py
