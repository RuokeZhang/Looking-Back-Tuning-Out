#!/bin/bash
#SBATCH --job-name=replay-q12
#SBATCH --partition=ckpt-all
#SBATCH --gpus-per-node=a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --array=0-15%4
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export MPLCONFIGDIR="$PWD/mpl-cache"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
methods=(none consistent canon_rel canon)
method=${methods[SLURM_ARRAY_TASK_ID / 4]}
group=$((SLURM_ARRAY_TASK_ID % 4))
if (( group == 3 )); then
  script=continuous.py
  args=(--seed 0 --seeds 8)
  output="q1-continuous-${method}.json"
else
  seed=$((401 + group))
  script=train.py
  args=(--seed "$seed" --seeds 32 --fixed_speaker 0.75)
  output="q2-${seed}-${method}.json"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python3 -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
.venv/bin/python3 -u "$script" "${args[@]}" --ratio 0.8 --timesteps 10000000 --methods "$method" --out "$output"
