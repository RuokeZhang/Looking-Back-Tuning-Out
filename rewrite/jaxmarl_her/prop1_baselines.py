"""Compare the lock-in proposition's parameter-free predictor with simpler predictors of final message use.

Reads results/prop2_geometry.json (written by prop2_geometry.py) and prints Spearman correlations over all cells and over
cells with q >= 0.75, plus the majority-threshold classification used in the paper. Writes results/prop1_baselines.json.
"""
import json
import numpy as np
from scipy.stats import spearmanr

K = 3


def igm(q):
    """I(G;M) in bits of the fixed channel: right word w.p. q, uniform word otherwise."""
    pc, po = q + (1 - q) / K, (1 - q) / K
    h = -(pc * np.log2(pc)) - ((K - 1) * po * np.log2(po) if po > 0 else 0.0)
    return np.log2(K) - h


cells = [c for c in json.load(open("results/prop2_geometry.json"))["cells"] if c["msg_use"] is not None]
preds = {
    "prop1_not_locked": lambda c: c["not_locked"],
    "neg_rho": lambda c: -c["rho"],
    "q": lambda c: c["q"],
    "lemma_bound": lambda c: (1 - c["rho"]) * igm(c["q"]) if c["rule"] == "naive" else igm(c["q"]),
}
out = {}
for tag, sub in (("all", cells), ("q>=0.75", [c for c in cells if c["q"] >= 0.75])):
    mu = [c["msg_use"] for c in sub]
    out[tag] = {k: float(spearmanr([f(c) for c in sub], mu).correlation) for k, f in preds.items()}
    out[tag]["n"] = len(sub)
locked = [c["msg_use"] for c in cells if c["not_locked"] < 0.5]
free = [c["msg_use"] for c in cells if c["not_locked"] >= 0.5 and c["q"] >= 0.75]
out["majority_locked_max_msg_use"] = max(locked)
out["majority_free_q75_min_msg_use"] = min(free)
out["n_locked"], out["n_free_q75"] = len(locked), len(free)
print(json.dumps(out, indent=1))
json.dump(out, open("results/prop1_baselines.json", "w"), indent=1)
