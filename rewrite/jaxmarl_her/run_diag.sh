#!/bin/bash
# K-scaling diagnostics: is the K>=8 failure about communication, optimisation pacing, or the listener?
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=16; M=none,naive,consistent
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
# D1: perfect fixed speaker (q=1) -> removes speaker learning entirely
for k in 3 5 8 12; do run --k $k --seeds $S --fixed_speaker 1.0 --methods $M --out results/diag/oracle_K$k.json; done
# D2: 4x updates per env step, 4x batch (16x samples), learned speaker
for k in 5 8 12; do run --k $k --seeds $S --ne 5 --batch 128 --methods $M --out results/diag/pace_K$k.json; done
# D2b: both
for k in 8 12; do run --k $k --seeds $S --fixed_speaker 1.0 --ne 5 --batch 128 --methods $M --out results/diag/oracle_pace_K$k.json; done
echo DONE
