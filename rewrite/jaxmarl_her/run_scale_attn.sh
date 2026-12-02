#!/bin/bash
# 32-seed K-scaling with the attention listener (learned and perfect speaker), with intervention tests
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; M=none,naive,consistent
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for k in 3 5 8 12; do run --k $k --seeds $S --listener attn --methods $M --out results/attn/attn_K$k.json; done
for k in 3 5 8 12; do run --k $k --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out results/attn/attn_oracle_K$k.json; done
echo DONE
