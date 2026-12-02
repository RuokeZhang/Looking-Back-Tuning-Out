#!/bin/bash
# Cross-play (speaker of seed i+1 with listener of seed i), learned speakers, 32 seeds.
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
while ! grep -q DONE results/switchctl.log 2>/dev/null; do sleep 30; done
mkdir -p results/xplay
$PY her_slk.py --k 3 --seeds 32 --methods none,naive,consistent --out results/xplay/mlp_K3.json 2>&1 | grep -E "^K=|rror"
$PY her_slk.py --k 3 --seeds 32 --listener attn --methods none,naive,consistent --out results/xplay/attn_K3.json 2>&1 | grep -E "^K=|rror"
echo DONE
