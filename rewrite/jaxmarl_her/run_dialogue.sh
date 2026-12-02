#!/bin/bash
# Multi-turn dialogue: 32 seeds, five replay rules, K in {3,8}, R in {1,3}; controls (non-responsive listener,
# perfect speaker, learned listener words). Waits for the shared GPU to be free; jobs run one at a time.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.1   # ~3 GB: the GPU is shared with other runs
S=32; D=results/dialogue; mkdir -p $D
gpu_free() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4500 ]; }
run() {
  while ! gpu_free; do sleep 60; done
  echo "### $*"; $PY her_dialogue.py "$@" 2>&1 | grep -E "^K=|Error|error"
}
for k in 3 8; do
  run --k $k --rounds 1 --lwords ask --seeds $S --out $D/ask_K${k}_R1.json
  run --k $k --rounds 3 --lwords ask --seeds $S --out $D/ask_K${k}_R3.json
done
for k in 3 8; do
  run --k $k --rounds 3 --lwords list --seeds $S --out $D/list_K${k}_R3.json
  run --k $k --rounds 3 --lwords ask --oracle 1.0 --seeds $S --out $D/oracle_ask_K${k}_R3.json
  run --k $k --rounds 3 --lwords learned --seeds $S --out $D/learned_K${k}_R3.json
done
echo DONE
