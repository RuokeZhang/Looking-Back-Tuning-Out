#!/bin/bash
# Merged rules: message borrowing (speed, consistency) with a ratio that backs off over training, either gated by
# grounding (borrow_gate: rho * (1 - I(Z;M)/I(G;M))) or on a fixed schedule (borrow_decay: rho -> rho/4).
# 8 seeds, seed key 0: pairs with results/simple8/.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; M=borrow_gate,borrow_decay
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --methods $M --out results/simple8/merge_mlp_K3.json
run --k 3 --seeds $S --listener attn --methods $M --out results/simple8/merge_attn_K3.json
run --k 8 --seeds $S --listener attn --methods $M --out results/simple8/merge_attn_K8.json
run --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods $M --out results/simple8/merge_attn_q0.75_K3.json
run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/simple8/merge_attn_oracle_K8.json
run --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/simple8/merge_attn_oracle_K12.json
echo DONE
