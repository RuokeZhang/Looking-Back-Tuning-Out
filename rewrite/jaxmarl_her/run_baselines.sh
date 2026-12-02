#!/bin/bash
# Reviewer baselines: message masking in relabeled samples; standard HER + positive-listening bias; TCHR + positive listening.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/gamma.log 2>/dev/null; do sleep 30; done
mkdir -p results/base
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds 32 --methods mask --out results/base/mlp_K3_mask.json
run --k 3 --seeds 32 --pl 0.1 --methods naive,consistent --out results/base/mlp_K3_pl.json
for k in 3 8; do
  run --k $k --seeds 32 --listener attn --methods mask --out results/base/attn_K${k}_mask.json
  run --k $k --seeds 32 --listener attn --pl 0.1 --methods naive,consistent --out results/base/attn_K${k}_pl.json
done
run --k 8 --seeds 32 --listener attn --fixed_speaker 1.0 --methods mask --out results/base/attn_oracle_K8_mask.json
echo DONE
