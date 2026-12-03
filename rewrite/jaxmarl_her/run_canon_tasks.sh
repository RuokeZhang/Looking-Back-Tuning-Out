#!/bin/bash
# Canonical replay on reference and hold the door (3 runs x 32 seeds). Door: canon only (none/standard/TCHR replicates
# exist in results/S_door_sparse.json and results/rep/door_s{1,2}.json). Reference: canon at key 0 pairs with
# results/S_ref_sparse_r0.8.json; keys 1, 2 run all rules so reference gets three runs too.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
O=results/canon_rep
f() { grep -vE "^Importing|^Submoduled"; }
for s in 0 1 2; do echo "### door s$s"; $PY her_door.py --seed $s --seeds 32 --methods canon --out $O/door_canon_s$s.json 2>&1 | f; done
echo "### ref s0"; $PY her_ref.py --seed 0 --seeds 32 --ontarget --mixer vdn --methods canon --out $O/ref_canon_s0.json 2>&1 | f
for s in 1 2; do echo "### ref s$s"; $PY her_ref.py --seed $s --seeds 32 --ontarget --mixer vdn --methods none,naive,consistent,canon --out $O/ref_s$s.json 2>&1 | f; done
echo DONE
