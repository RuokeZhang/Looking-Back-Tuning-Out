#!/bin/bash
# Independent replicates (seed keys 1 and 2, 32 seeds each) of the main comparisons, plus the importance-reweighting rule.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; M=none,naive,consistent
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
# reweighting at the original key (pairs with the existing results)
run --k 3 --seeds $S --methods reweight --out results/rep/mlp_K3_reweight_s0.json
run --k 3 --seeds $S --listener attn --methods reweight --out results/rep/attn_K3_reweight_s0.json
run --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --methods reweight --out results/rep/attn_oracle_K3_reweight_s0.json
run --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods none,naive,consistent,reweight --out results/rep/attn_q0.75_K3_s0.json
run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods reweight --out results/rep/attn_oracle_K8_reweight_s0.json
for s in 1 2; do
  run --seed $s --k 3 --seeds $S --methods $M,reweight --out results/rep/mlp_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --methods $M,reweight --out results/rep/attn_K3_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --methods $M --out results/rep/attn_K8_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/rep/attn_oracle_K8_s$s.json
  run --seed $s --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/rep/attn_oracle_K12_s$s.json
  echo "### door seed $s"; $PY her_door.py --seed $s --seeds $S --out results/rep/door_s$s.json 2>&1 | grep -vE "^Importing|^Submoduled"
done
echo DONE
