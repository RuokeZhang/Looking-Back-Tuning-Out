#!/bin/bash
# Decoder-probability embedding listener (--emb 2): message path feeds q(g|m) times the goal embeddings, trained only by
# the alignment loss; the navigator is trained only through the goal path. 8 seeds, seed key 0: pairs with the
# none/consistent runs in results/simple8/.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/tmp/claude-37612/-homes-iws-myan266/7175aa16-3b18-460f-9daa-6d485c2584b6/scratchpad/venv-jax/bin/python
S=8
run() { echo "### $*"; $PY her_slk.py "$@" 2>&1 | grep -E "^K=|Error|error" ; }
run --k 3 --seeds $S --emb 2 --methods emb --out results/simple8/emb2_mlp_K3.json
run --k 3 --seeds $S --emb 2 --listener attn --methods emb --out results/simple8/emb2_attn_K3.json
run --k 8 --seeds $S --emb 2 --listener attn --methods emb --out results/simple8/emb2_attn_K8.json
run --k 3 --seeds $S --emb 2 --listener attn --fixed_speaker 0.75 --methods emb --out results/simple8/emb2_attn_q0.75_K3.json
run --k 8 --seeds $S --emb 2 --listener attn --fixed_speaker 1.0 --methods emb --out results/simple8/emb2_attn_oracle_K8.json
run --k 12 --seeds $S --emb 2 --listener attn --fixed_speaker 1.0 --methods emb --out results/simple8/emb2_attn_oracle_K12.json
echo DONE
