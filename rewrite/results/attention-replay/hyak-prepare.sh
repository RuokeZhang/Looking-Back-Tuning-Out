#!/bin/bash
#SBATCH --job-name=replay-env
#SBATCH --account=stf
#SBATCH --partition=cpu-g2
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export UV_CACHE_DIR="$PWD/uv-cache"
export MPLCONFIGDIR="$PWD/mpl-cache"
"$HOME/.local/bin/uv" venv --python /usr/bin/python3.12 --allow-existing .venv
"$HOME/.local/bin/uv" pip install --python .venv/bin/python3 'jax[cuda12]==0.4.38' 'jaxmarl==0.2.0' 'flax==0.10.4' 'optax==0.2.4'
"$HOME/.local/bin/uv" pip freeze --python .venv/bin/python3 > environment.txt
