#!/bin/bash
#SBATCH --job-name=chr-word-swap
#SBATCH --account=stf
#SBATCH --partition=gpu-l40s,gpu-l40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export MPLCONFIGDIR="$PWD/mpl-cache"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun /gscratch/stf/cutecat/replay-q12-20261202/.venv/bin/python3 -u probe_listener.py --trainer . --output results --shard "$SLURM_ARRAY_TASK_ID" --require-gpu
