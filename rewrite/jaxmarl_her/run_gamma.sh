#!/bin/bash
# Prop. 2 prediction: higher discount flattens the gap ratio, so standard HER should keep communication to higher rho.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/attn/scale.log 2>/dev/null; do sleep 30; done
mkdir -p results/gamma
for g in 0.8 0.9 0.95 0.98; do for r in 0.2 0.4 0.6; do
  echo "### gamma $g rho $r"
  $PY her_slk.py --k 3 --seeds 16 --gamma $g --ratio $r --fixed_speaker 1.0 --methods naive --out results/gamma/g${g}_r${r}.json 2>&1 | grep -E "^K=|rror"
done; done
for g in 0.8 0.9 0.95 0.98; do echo "### gamma $g none"; $PY her_slk.py --k 3 --seeds 16 --gamma $g --fixed_speaker 1.0 --methods none --out results/gamma/g${g}_none.json 2>&1 | grep -E "^K=|rror"; done
echo DONE
