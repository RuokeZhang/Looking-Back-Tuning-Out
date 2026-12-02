#!/bin/bash
# 32-seed main results, relabel-ratio sweep and speaker-design ablation. Logs to results/scale_up.log
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32
run() { echo "### $*"; $PY "$@" 2>&1 | grep -v -iE "warn|W1201|submodul|Importing" | tail -3; }
for r in 0.8 0.5 0.2; do
  run her_sl.py --mixer iql --speaker bandit --ps 0.1 --layers 4 --hidden 64 --seeds $S --reward sparse --ontarget --ratio $r --out results/S_sl_sparse_r$r.json
  run her_sl.py --mixer iql --speaker bandit --ps 0.1 --layers 4 --hidden 64 --seeds $S --reward dense --ratio $r --out results/S_sl_dense_r$r.json
  run her_ref.py --mixer vdn --ps 0.1 --seeds $S --reward sparse --ontarget --ratio $r --out results/S_ref_sparse_r$r.json
  run her_ref.py --mixer vdn --ps 0.1 --seeds $S --reward dense --ratio $r --out results/S_ref_dense_r$r.json
done
# speaker-design ablation at ratio .8
run her_sl.py --mixer iql --speaker bandit --ps 0.0 --layers 4 --hidden 64 --seeds $S --reward sparse --ontarget --out results/S_abl_sl_sparse_nops.json
run her_sl.py --mixer iql --speaker bandit --ps 0.0 --layers 4 --hidden 64 --seeds $S --reward dense --out results/S_abl_sl_dense_nops.json
run her_sl.py --mixer iql --speaker td --layers 4 --hidden 64 --seeds $S --reward sparse --ontarget --methods none,naive,consistent --out results/S_abl_sl_sparse_td.json
run her_sl.py --mixer vdn --speaker td --layers 4 --hidden 64 --seeds $S --reward dense --methods none,naive,consistent --out results/S_abl_sl_dense_td.json
run her_ref.py --mixer vdn --ps 0.0 --seeds $S --reward sparse --ontarget --out results/S_abl_ref_sparse_nops.json
run her_ref.py --mixer vdn --ps 0.0 --seeds $S --reward dense --out results/S_abl_ref_dense_nops.json
echo DONE
