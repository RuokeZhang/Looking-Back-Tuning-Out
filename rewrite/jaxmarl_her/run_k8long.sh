#!/bin/bash
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/extra_runs.log 2>/dev/null; do sleep 30; done
echo "### K=8 sparse, 3e7 steps"
$PY her_slk.py --k 8 --seeds 16 --reward sparse --timesteps 3e7 --methods none,naive,consistent --out results/K8_sparse_long.json 2>&1 | grep -E "^K="
echo DONE
