#!/bin/bash
#SBATCH --job-name=chr-lm-hints
#SBATCH --account=stf
#SBATCH --partition=gpu-l40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
root="$SLURM_SUBMIT_DIR"
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/chr-hints-${SLURM_JOB_ID}.XXXXXX")
tar -xf "$root/deps.tar" -C "$stage"
cp -R "$root/model" "$stage/model"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for rule in tchr canon_rel canon; do
  output="$root/results/natural-q075-$rule-s0.json"
  if [[ -s "$output" ]]; then continue; fi
  srun apptainer exec --nv --cleanenv --bind /gscratch --bind "$stage:/experiment" \
    --env "PYTHONPATH=/experiment/deps,HF_HOME=/experiment/cache,HF_HUB_OFFLINE=1,PYTHONDONTWRITEBYTECODE=1" \
    /gscratch/stf/cutecat/llm/images/pytorch-25.01.sif \
    python3 -u "$root/lm_pilot.py" --model /experiment/model --hints natural --rule "$rule" \
    --seed 0 --rho 0.8 --q 0.75 --tau 1 --iters 100 --collect 64 --updates 2 --batch 32 \
    --eval_n 128 --eval_every 25 --out "$output.partial"
  mv "$output.partial" "$output"
done
