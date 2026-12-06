#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:15:00
#SBATCH -J partnr-ground
#SBATCH -o ground-%j.log
set -e
export PYTHONPATH="$PWD/llawco/LLawCo_partnr"
../hindsight/.venv/bin/python3 -u grounding/train.py
