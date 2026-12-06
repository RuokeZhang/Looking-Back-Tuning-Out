#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:20:00
#SBATCH -J cook-her
#SBATCH -o cook-%j.log
set -eu
export UV_CACHE_DIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
uv venv --python 3.12 --allow-existing env
uv pip install --python env/bin/python3 'jax[cuda12]==0.5.3' flax==0.10.6 chex==0.1.89 gymnax jaxtyping safetensors matplotlib pillow
export PYTHONPATH="$PWD/JaxMARL"
env/bin/python3 -c 'import jax,jaxmarl; print(jax.devices()); assert jax.default_backend()=="gpu"'
for i in {1..30}; do test ! -f kitchen.py || break; sleep 2; done
if test -f kitchen.py; then env/bin/python3 -u kitchen.py; fi
