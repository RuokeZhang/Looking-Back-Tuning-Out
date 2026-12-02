"""Between-run variability: the original 32-seed run (seed key 0) and two independent replicates (keys 1, 2).

For each configuration and rule: success in each run, the mean over runs, the spread (max - min) and standard deviation
of run means, the pooled 96-seed mean and standard error, and the TCHR - none gap in each run.
Writes results/rep/summary.json and ../paper/figures/rep_table.tex.
"""
import json, os
import numpy as np

CFG = [  # label, original file, replicate pattern, success column
    ("MLP, learned, $K{=}3$", "results/K3_sparse_mech.json", "results/rep/mlp_K3_s{}.json", 1),
    ("Attn., learned, $K{=}3$", "results/attn/attn_K3.json", "results/rep/attn_K3_s{}.json", 1),
    ("Attn., learned, $K{=}8$", "results/attn/attn_K8.json", "results/rep/attn_K8_s{}.json", 1),
    ("Attn., perfect, $K{=}8$", "results/attn/attn_oracle_K8.json", "results/rep/attn_oracle_K8_s{}.json", 1),
    ("Attn., perfect, $K{=}12$", "results/attn/attn_oracle_K12.json", "results/rep/attn_oracle_K12_s{}.json", 1),
    ("Hold the door", "results/S_door_sparse.json", "results/rep/door_s{}.json", 0),
]
RULES = ["none", "naive", "consistent"]


def succ(f, m, col):
    if not os.path.exists(f):
        return None
    d = json.load(open(f))["methods"]
    return None if m not in d else np.array(d[m]["final"])[:, col]


out, rows = {}, []
for lab, f0, pat, col in CFG:
    out[lab] = {}
    for m in RULES:
        runs = [succ(f, m, col) for f in (f0, pat.format(1), pat.format(2))]
        runs = [r for r in runs if r is not None]
        means = np.array([r.mean() for r in runs])
        pool = np.concatenate(runs)
        out[lab][m] = dict(runs=means.tolist(), mean=float(means.mean()), spread=float(np.ptp(means)),
                           sd_runs=float(means.std(ddof=1)) if len(means) > 1 else None,
                           pooled=float(pool.mean()), pooled_se=float(pool.std(ddof=1) / np.sqrt(len(pool))),
                           within_se=float(np.mean([r.std(ddof=1) / np.sqrt(len(r)) for r in runs])), n=len(pool))
    gaps = np.array(out[lab]["consistent"]["runs"]) - np.array(out[lab]["none"]["runs"])
    out[lab]["gap_tchr_none"] = gaps.tolist()
    o = out[lab]
    cell = lambda m: f"{o[m]['pooled']:.3f} $\\pm$ {o[m]['pooled_se']:.3f} ({o[m]['spread']:.3f})"
    rows.append(f"{lab} & " + " & ".join(cell(m) for m in RULES)
                + f" & {gaps.min():+.3f} to {gaps.max():+.3f}\\\\")
json.dump(out, open("results/rep/summary.json", "w"), indent=1)
open("../paper/figures/rep_table.tex", "w").write("\n".join(rows) + "\n")
for lab in out:
    o = out[lab]
    print(lab, {m: (np.round(o[m]["runs"], 3).tolist(), round(o[m]["sd_runs"] or 0, 3), round(o[m]["within_se"], 3)) for m in RULES},
          "gap", np.round(o["gap_tchr_none"], 3).tolist())
