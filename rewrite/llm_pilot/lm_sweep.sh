#!/bin/bash
# LM pilot grid. Usage: bash lm_sweep.sh [parallel_jobs]   (writes lm_results/*.json, lm_logs/*.log)
cd "$(dirname "$0")"
mkdir -p lm_results lm_logs
J=${1:-6}
for s in 0 1 2; do for h in natural code; do for r in none standard tchr; do
  name=${h}_${r}_seed_$s
  [ -f lm_results/$name.json ] && continue
  echo "HF_HUB_OFFLINE=1 python lm_pilot.py --hints $h --rule $r --rho 0.8 --seed $s --iters 400 --out lm_results/$name.json > lm_logs/$name.log 2>&1"
done; done; done | xargs -P $J -I{} bash -c "{}"
