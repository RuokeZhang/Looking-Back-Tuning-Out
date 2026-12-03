#!/bin/bash
# Reference with SPARSE reward (her_ref.py defaults to dense; the paper's reference results are sparse, on-target, VDN).
# Key 0: canon only (pairs with results/S_ref_sparse_r0.8.json); keys 1, 2: all rules.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/canon_rep
f() { grep -vE "^Importing|^Submoduled"; }
A="--reward sparse --ontarget --mixer vdn --seeds 32"
echo "### ref s0"; $PY her_ref.py --seed 0 $A --methods canon --out $O/ref_canon_s0.json 2>&1 | f
for s in 1 2; do echo "### ref s$s"; $PY her_ref.py --seed $s $A --methods none,naive,consistent,canon --out $O/ref_s$s.json 2>&1 | f; done
echo DONE
