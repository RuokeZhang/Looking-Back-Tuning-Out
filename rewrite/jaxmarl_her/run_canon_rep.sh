#!/bin/bash
# Replicates of canonical-message replay (canon: all samples; canon_rel: relabeled only), 3 runs x 32 seeds
# (seed keys 0, 1, 2). Discrete settings with a noisy or learned speaker; existing none/standard/TCHR/TCHR-log
# replicates are reused where they exist (results/{K3_sparse_mech,attn,rep,lead}), and run here for q=0.5 and q=0.9.
# Continuous S-L: all rules here (TCHR-log is not implemented for continuous messages).
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=32; O=results/canon_rep
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
for s in 0 1 2; do
  run --seed $s --k 3 --seeds $S --methods canon,canon_rel --out $O/mlp_K3_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --methods canon,canon_rel --out $O/attn_K3_s$s.json
  run --seed $s --k 8 --seeds $S --listener attn --methods canon,canon_rel --out $O/attn_K8_s$s.json
  run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker 0.75 --methods canon,canon_rel --out $O/attn_q0.75_K3_s$s.json
  for q in 0.5 0.9; do
    run --seed $s --k 3 --seeds $S --listener attn --fixed_speaker $q --methods none,naive,consistent,borrow_gate,canon,canon_rel --out $O/attn_q${q}_K3_s$s.json
  done
done
for s in 0 1 2; do
  echo "### continuous S-L seed $s"
  $PY her_sl_cont.py --seed $s --seeds $S --methods none,naive,consistent,canon_rel,canon --out $O/cont_sl_s$s.json 2>&1 | grep -vE "^Importing|^Submoduled"
done
echo DONE
