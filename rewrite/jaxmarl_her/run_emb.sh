#!/bin/bash
# Embedding listener (rule emb): messages and goals read through separate embeddings, relabeled samples train the goal
# path, message path trained on original pairs + alignment loss. Seed key 0, 32 seeds, pairs with existing results.
# Also two independent replicates of the count-based belief listener in its two most striking settings.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --emb 1 --methods emb --out results/emb/mlp_K3.json
run --k 3 --seeds $S --emb 1 --listener attn --methods emb --out results/emb/attn_K3.json
run --k 8 --seeds $S --emb 1 --listener attn --methods emb --out results/emb/attn_K8.json
run --k 8 --seeds $S --emb 1 --listener attn --align 0 --methods emb --out results/emb/attn_K8_noalign.json
run --k 3 --seeds $S --emb 1 --listener attn --fixed_speaker 0.75 --methods emb --out results/emb/attn_q0.75_K3.json
run --k 8 --seeds $S --emb 1 --listener attn --fixed_speaker 1.0 --methods emb --out results/emb/attn_oracle_K8.json
run --k 12 --seeds $S --emb 1 --listener attn --fixed_speaker 1.0 --methods emb --out results/emb/attn_oracle_K12.json
run --k 12 --seeds $S --emb 1 --listener attn --methods emb --out results/emb/attn_K12.json
for s in 1 2; do
  run --seed $s --k 3 --seeds $S --methods belief --out results/emb/belief_mlp_K3_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --methods belief --out results/emb/belief_attn_K8_s$s.json
done
echo DONE
