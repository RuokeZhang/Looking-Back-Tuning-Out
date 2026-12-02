#!/bin/bash
# Own-view listener (its moves see only its own words): where regenerating the speaker's turns alone is not enough.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.1   # ~3 GB: the GPU is shared with other runs
S=32; D=results/dialogue
while ! grep -q DONE $D/run.log; do sleep 60; done
gpu_free() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4500 ]; }
run() {
  while ! gpu_free; do sleep 60; done
  echo "### $*"; $PY her_dialogue.py "$@" 2>&1 | grep -E "^K=|Error|error"
}
for k in 3 8; do
  run --k $k --rounds 3 --lwords ask --lview own --seeds $S --out $D/own_ask_K${k}_R3.json
  run --k $k --rounds 3 --lwords ask --lview own --oracle 1.0 --seeds $S --out $D/own_oracle_ask_K${k}_R3.json
done
echo DONE
