#!/bin/bash
# Round-4 rules (literature_update_round4.md): logged-channel TCHR (tchr_emp), any-goal TCHR (tchr_any),
# message dropout without relabeling (dropmsg), QMDP belief listener (belief); masking rerun with corrected I(K;M) logging.
# Seed key 0, 32 seeds: pairs with the existing results. Waits for run_rep.sh to finish first.
while pgrep -f run_rep.sh >/dev/null; do sleep 60; done
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --methods tchr_emp,tchr_any,dropmsg,belief,mask --out results/rules/mlp_K3.json
run --k 3 --seeds $S --listener attn --methods tchr_emp,tchr_any,dropmsg,belief --out results/rules/attn_K3.json
run --k 3 --seeds $S --listener attn --fixed_speaker 1.0 --methods tchr_emp,tchr_any,belief --out results/rules/attn_oracle_K3.json
run --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods tchr_emp,tchr_any,belief --out results/rules/attn_q0.75_K3.json
run --k 8 --seeds $S --listener attn --fixed_speaker 1.0 --methods tchr_emp,tchr_any,belief --out results/rules/attn_oracle_K8.json
run --k 8 --seeds $S --listener attn --methods tchr_emp,belief --out results/rules/attn_K8.json
run --k 12 --seeds $S --listener attn --fixed_speaker 1.0 --methods tchr_emp,belief --out results/rules/attn_oracle_K12.json
echo DONE
