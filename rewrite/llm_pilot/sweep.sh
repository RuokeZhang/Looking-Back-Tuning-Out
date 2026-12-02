#!/bin/bash
# Full pilot grid. Usage: bash sweep.sh [parallel_jobs]   (writes results/*.json, logs/*.log)
cd "$(dirname "$0")"
mkdir -p results logs
J=${1:-12}
ITERS=${ITERS:-3000}
{
for s in 0 1 2 3 4 5 6 7; do
  # A: main comparison
  for r in none standard tchr; do echo "--rule $r --rho 0.8 --q 1.0 --tau 1.0 --seed $s"; done
  # B: relabeling ratio
  for r in standard tchr; do for rho in 0.2 0.4 0.6; do echo "--rule $r --rho $rho --q 1.0 --tau 1.0 --seed $s"; done; done
  # C: unreliable teacher
  echo "--rule none --rho 0.8 --q 0.75 --tau 1.0 --seed $s"
  for r in standard tchr; do for rho in 0.5 0.8; do echo "--rule $r --rho $rho --q 0.75 --tau 1.0 --seed $s"; done; done
  # D: sampling temperature
  for r in none standard tchr; do for t in 0.5 2.0; do echo "--rule $r --rho 0.8 --q 1.0 --tau $t --seed $s"; done; done
done
} | while read args; do
  name=$(echo $args | sed 's/--//g; s/ /_/g')
  [ -f results/$name.json ] && continue
  echo "OMP_NUM_THREADS=1 python pilot.py $args --iters $ITERS --out results/$name.json > logs/$name.log 2>&1"
done | xargs -P $J -I{} bash -c "{}"
