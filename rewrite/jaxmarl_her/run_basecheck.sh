#!/bin/bash
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds 32 --ratio 0.2 --methods mask,none --out results/base/mlp_K3_mask_r0.2.json
run --k 3 --seeds 32 --pl 0.01 --methods naive,consistent --out results/base/mlp_K3_pl0.01.json
run --k 3 --seeds 32 --listener attn --pl 0.01 --methods naive,consistent --out results/base/attn_K3_pl0.01.json
run --k 8 --seeds 32 --listener attn --pl 0.01 --methods naive --out results/base/attn_K8_pl0.01.json
echo DONE
