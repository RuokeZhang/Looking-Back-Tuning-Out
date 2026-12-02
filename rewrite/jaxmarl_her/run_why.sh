#!/bin/bash
# What does the belief listener have that the message-level fixes lack? Three settings spanning its margin
# (MLP K3: 0.19; attention learned K8: 0.35; attention perfect K8: 0.07), 32 seeds, seed key 0.
#  t0          : TCHR / none with the message available at t=0 (belief's navigator sees its goal from t=0)
#  belief rho=0: belief without relabeling (how much does relabeling still help it?)
#  belief_1pass: belief training, acts in one pass on the decoded distribution (is QMDP mixing needed?)
#  tchr_dec    : TCHR whose listener reads the count posterior b(.|m) instead of the word (protocol/navigation split)
while pgrep -f "run_belief_re[p].sh" >/dev/null; do sleep 60; done
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/why
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for cfg in "mlp_K3|--k 3" "attn_K8|--k 8 --listener attn" "attn_oracle_K8|--k 8 --listener attn --fixed_speaker 1.0"; do
  tag=${cfg%%|*}; args=${cfg#*|}
  run $args --seeds $S --methods belief_1pass,tchr_dec --out $O/${tag}_dec.json
  run $args --seeds $S --t0 1 --methods none,consistent --out $O/${tag}_t0.json
  run $args --seeds $S --ratio 0 --methods belief --out $O/${tag}_belief_rho0.json
done
echo DONE
