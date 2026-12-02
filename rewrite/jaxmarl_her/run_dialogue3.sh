#!/bin/bash
# Second seed set (--seed 1) for the close calls: TCHR-speaker vs full regeneration, learned speaker, K=3, R=3.
# With the non-responsive `list` listener the two rules are the same algorithm, so their gap measures run-to-run noise.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.1
S=32; D=results/dialogue
while ! grep -q DONE $D/run2.log; do sleep 60; done
gpu_free() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4500 ]; }
run() {
  while ! gpu_free; do sleep 60; done
  echo "### $*"; $PY her_dialogue.py "$@" 2>&1 | grep -E "^K=|Error|error"
}
run --k 3 --rounds 3 --lwords ask --seeds $S --seed 1 --methods tchr_s,tchr_full --out $D/ask_K3_R3_seed1.json
run --k 3 --rounds 3 --lwords list --seeds $S --seed 1 --methods tchr_s,tchr_full --out $D/list_K3_R3_seed1.json
echo DONE
