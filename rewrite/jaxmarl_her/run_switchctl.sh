#!/bin/bash
# Switch-experiment control: TCHR from scratch for the same 2e7 steps as the switch runs.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/baselines.log 2>/dev/null; do sleep 30; done
$PY her_slk.py --k 3 --seeds 32 --timesteps 2e7 --methods consistent,none --out results/trap/scratch_2e7.json 2>&1 | grep -E "^K=|rror"
echo DONE
