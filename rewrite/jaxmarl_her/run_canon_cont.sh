#!/bin/bash
# Canonical-message replay with continuous messages (TD3 listener, learned continuous speaker; sparse S-L).
# canon_rel: relabeled samples get the speaker's noiseless message for z; canon: every sample gets it for its reward goal.
# 8 seeds, seed key 0, same seeds across rules. Runs after run_canon.sh.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
while pgrep -f "run_cano[n].sh" >/dev/null; do sleep 60; done
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
echo "### continuous S-L, 8 seeds"
$PY her_sl_cont.py --seeds 8 --methods none,naive,consistent,canon_rel,canon --out results/canon/cont_sl.json 2>&1 | grep -vE "^Importing|^Submoduled"
echo DONE
