#!/bin/bash
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/trap_runs.log 2>/dev/null; do sleep 30; done
echo "### mechanism rerun with I(Z;M)"
$PY her_slk.py --k 3 --seeds 32 --reward sparse --methods none,naive,consistent --out results/K3_sparse_mech.json 2>&1 | grep -E "^K="
echo DONE
