#!/bin/bash
# Screen of canonical-message replay (canon: every replayed message = speaker's mode message for the reward goal;
# canon_rel: relabeled samples only) against none, TCHR and the goal-trained one-pass listener, same 8 seeds.
# Plus a speaker-reliability sweep (q = 0.5, 0.9) at K=3. Runs alongside run_abl.sh.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8; M=none,consistent,canon,canon_rel,belief_1pass; O=results/canon
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --methods $M --out $O/mlp_K3.json
run --k 3 --seeds $S --listener attn --methods $M --out $O/attn_K3.json
run --k 8 --seeds $S --listener attn --methods $M --out $O/attn_K8.json
for q in 0.5 0.75 0.9; do run --k 3 --seeds $S --listener attn --fixed_speaker $q --methods $M --out $O/attn_q${q}_K3.json; done
run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out $O/attn_oracle_K8.json
run --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods $M --out $O/attn_oracle_K12.json
echo DONE
