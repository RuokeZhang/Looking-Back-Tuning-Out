#!/bin/bash
# Mechanism-informed simple fixes: message borrowing (borrow: message of a fresh same-goal episode, no speaker query)
# and grounding-gated standard relabeling (gated: rho * I(Z;M)/I(G;M)). Seed key 0, 32 seeds; waits for run_emb.sh.
while pgrep -f run_emb.sh >/dev/null; do sleep 60; done
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; M=borrow,gated
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --methods $M --out results/simple/mlp_K3.json
run --k 3 --seeds $S --listener attn --methods $M --out results/simple/attn_K3.json
run --k 8 --seeds $S --listener attn --methods $M --out results/simple/attn_K8.json
run --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods $M --out results/simple/attn_q0.75_K3.json
run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/simple/attn_oracle_K8.json
run --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods borrow --out results/simple/attn_oracle_K12.json
for s in 1 2; do run --seed $s --k 3 --seeds $S --methods borrow --out results/simple/mlp_K3_borrow_s$s.json; done
echo DONE
