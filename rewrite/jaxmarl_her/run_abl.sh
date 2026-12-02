#!/bin/bash
# Ablations requested in review: (a) belief listener without relabeling (rho=0); (b) TCHR and no relabeling with the
# message available from t=0 (the belief navigator sees its goal from t=0); (c) borrowing without the gate, three runs.
# 32 seeds. (a) and (b) moved to run_why.sh on three settings; this script now runs (c). Waits for run_why.sh.
while pgrep -f "run_(belief_re[p]|wh[y]).sh" >/dev/null; do sleep 60; done
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
set6() {  # args after the setting flags
  run --k 3 --seeds $S "$@" --out $OUT/mlp_K3$SUF.json
  run --k 3 --seeds $S --listener attn "$@" --out $OUT/attn_K3$SUF.json
  run --k 8 --seeds $S --listener attn "$@" --out $OUT/attn_K8$SUF.json
  run --k 3 --seeds $S --listener attn --fixed_speaker 0.75 "$@" --out $OUT/attn_q0.75_K3$SUF.json
  run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 "$@" --out $OUT/attn_oracle_K8$SUF.json
  run --k 12 --seeds $S --listener attn --fixed_speaker 1.0 "$@" --out $OUT/attn_oracle_K12$SUF.json
}
OUT=results/abl
for s in 0 1 2; do SUF=_borrow_s$s; set6 --seed $s --methods borrow; done
echo DONE
