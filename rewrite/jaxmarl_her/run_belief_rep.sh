#!/bin/bash
# Count-based belief listener: seed keys 1, 2 for the four settings that had one run (results/rules/*, key 0).
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 1 2; do
  run --seed $s --k 3 --seeds $S --listener attn --methods belief --out results/lead/belief_attn_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods belief --out results/lead/belief_attn_q0.75_K3_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods belief --out results/lead/belief_attn_oracle_K8_s$s.json
  run --seed $s --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods belief --out results/lead/belief_attn_oracle_K12_s$s.json
done
echo DONE
