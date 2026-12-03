#!/bin/bash
# CHR without relabeling (rho=0): canonical (noiseless) messages for the original goal only, i.e. denoising alone.
# Separates CHR's denoising from its relabeling. 3 runs x 32 seeds, the six discrete settings of Table fixes.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/canon_rep
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  A="--seed $s --seeds $S --ratio 0 --methods canon"
  run --k 3 $A --out $O/rho0_mlp_K3_s$s.json
  run --k 3 --listener attn $A --out $O/rho0_attn_K3_s$s.json
  run --k 8 --listener attn $A --out $O/rho0_attn_K8_s$s.json
  for q in 0.5 0.75 0.9; do run --k 3 --listener attn --fixed_speaker $q $A --out $O/rho0_attn_q${q}_K3_s$s.json; done
done
echo DONE
