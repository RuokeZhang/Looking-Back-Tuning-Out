#!/bin/bash
# D4: intervention tests (counterfactual message for j != g; mid-episode swap at T/2) on the configurations that communicate
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=16; M=none,naive,consistent
while ! grep -q DONE results/diag/diag2.log 2>/dev/null; do sleep 30; done
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds 32 --methods $M --out results/diag/swap_mlp_K3.json      # the paper's main configuration
for k in 3 8 12; do run --k $k --seeds $S --listener attn --methods $M --out results/diag/swap_attn_K$k.json; done
for k in 8 12; do run --k $k --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/diag/swap_attn_oracle_K$k.json; done
echo DONE
