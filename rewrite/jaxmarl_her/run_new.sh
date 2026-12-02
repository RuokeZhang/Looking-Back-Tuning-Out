#!/bin/bash
# Reviewer-requested experiments: staleness-correction baselines + MI tracking (K=3), goal-count scaling.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
run() { echo "### $*"; $PY "$@" 2>&1 | grep -v -iE "warn|W1201|submodul|Importing" | tail -5; }
run her_slk.py --k 3 --seeds 32 --reward sparse --out results/K3_sparse_all.json
run her_slk.py --k 3 --seeds 32 --reward dense --out results/K3_dense_all.json
for k in 5 8 12; do
  run her_slk.py --k $k --seeds 32 --reward sparse --methods none,naive,consistent,regen --out results/K${k}_sparse.json
done
for k in 5 8; do
  run her_slk.py --k $k --seeds 32 --reward dense --methods none,naive,consistent --out results/K${k}_dense.json
done
echo DONE
