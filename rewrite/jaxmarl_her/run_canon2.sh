#!/bin/bash
# Screen, part 2: canonical message from logged counts (canon_log: all samples; canon_log_rel: relabeled only).
# No speaker access. Same 8 seeds and settings as run_canon.sh, so results pair with it. Waits for run_canon.sh.

export XLA_PYTHON_CLIENT_PREALLOCATE=false
while pgrep -f "run_cano[n].sh" >/dev/null; do sleep 60; done
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; M=canon_log,canon_log_rel; O=results/canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --methods $M --out $O/log_mlp_K3.json
run --k 3 --seeds $S --listener attn --methods $M --out $O/log_attn_K3.json
run --k 8 --seeds $S --listener attn --methods $M --out $O/log_attn_K8.json
for q in 0.5 0.75 0.9; do run --k 3 --seeds $S --listener attn --fixed_speaker $q --methods $M --out $O/log_attn_q${q}_K3.json; done
run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out $O/log_attn_oracle_K8.json
run --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out $O/log_attn_oracle_K12.json
echo DONE
