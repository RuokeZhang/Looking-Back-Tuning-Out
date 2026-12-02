#!/bin/bash
# Communication-trap experiments (run after run_new.sh): ratio sweep, fixed-speaker phase diagram, switching.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/new_runs.log 2>/dev/null; do sleep 30; done
run() { echo "### $*"; $PY "$@" 2>&1 | grep -v -iE "warn|W1201|submodul|Importing" | tail -4; }
mkdir -p results/trap
# 1. fine relabel-ratio sweep, learned speaker
for r in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
  run her_slk.py --k 3 --seeds 16 --reward sparse --ratio $r --methods naive,consistent --out results/trap/ratio_$r.json
done
# 2. phase diagram: fixed speaker informativeness q x relabel ratio
for q in 0.0 0.25 0.5 0.75 1.0; do
  run her_slk.py --k 3 --seeds 16 --reward sparse --fixed_speaker $q --methods none --out results/trap/phase_q${q}_none.json
  for r in 0.2 0.4 0.6 0.8; do
    run her_slk.py --k 3 --seeds 16 --reward sparse --fixed_speaker $q --ratio $r --methods naive,consistent --out results/trap/phase_q${q}_r$r.json
  done
done
# 3. destruction vs prevention: no relabeling for the first half, then switch
for after in none naive consistent; do
  run her_slk.py --k 3 --seeds 32 --reward sparse --timesteps 2e7 --methods none --switch_at 0.5 --after $after --out results/trap/switch_none_to_$after.json
done
run her_slk.py --k 3 --seeds 32 --reward sparse --timesteps 2e7 --methods naive --switch_at 0.5 --after consistent --out results/trap/switch_naive_to_consistent.json
echo DONE
