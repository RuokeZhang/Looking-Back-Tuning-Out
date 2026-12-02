#!/bin/bash
# Replicates of the two leading rules: borrowing with a grounding-gated ratio (borrow_gate) and the decoder-probability
# embedding listener (--emb 2, rule emb). 32 seeds, seed keys 0, 1, 2; pairs with results/{K3_sparse_mech,attn,rep}.
# The q=0.75 cell also gets none/TCHR at keys 1, 2 (key 0 exists in results/rep/attn_q0.75_K3_s0.json).
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  run --seed $s --k 3 --seeds $S --methods borrow_gate --out results/lead/bg_mlp_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --methods borrow_gate --out results/lead/bg_attn_K3_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --methods borrow_gate --out results/lead/bg_attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods borrow_gate --out results/lead/bg_attn_q0.75_K3_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods borrow_gate --out results/lead/bg_attn_oracle_K8_s$s.json
  run --seed $s --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods borrow_gate --out results/lead/bg_attn_oracle_K12_s$s.json
  run --seed $s --k 3 --seeds $S --emb 2 --methods emb --out results/lead/e2_mlp_K3_s$s.json
  run --seed $s --k 3 --seeds $S --emb 2 --listener attn --methods emb --out results/lead/e2_attn_K3_s$s.json
  run --seed $s --k 8 --seeds $S --emb 2 --listener attn --methods emb --out results/lead/e2_attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --emb 2 --listener attn --fixed_speaker 0.75 --methods emb --out results/lead/e2_attn_q0.75_K3_s$s.json
  run --seed $s --k 8 --seeds $S --emb 2 --listener attn --fixed_speaker 1.0 --methods emb --out results/lead/e2_attn_oracle_K8_s$s.json
  run --seed $s --k 12 --seeds $S --emb 2 --listener attn --fixed_speaker 1.0 --methods emb --out results/lead/e2_attn_oracle_K12_s$s.json
done
for s in 1 2; do
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods none,consistent --out results/lead/base_attn_q0.75_K3_s$s.json
done
echo DONE
