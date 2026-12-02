"""Pooled comparison of the leading rules (borrow_gate, decoder-probability embedding listener) with no relabeling, TCHR
and the count-based belief listener: per-run final success and success averaged over training (AUC) for seed keys
0, 1, 2 (32 seeds each). Writes results/lead/summary.json."""
import json, os
import numpy as np

R = "results/"
CFG = {  # label: {rule: [files for keys 0,1,2]} ; rule name inside the file given after ':'
    "MLP K3": dict(none=["K3_sparse_mech.json", "rep/mlp_K3_s1.json", "rep/mlp_K3_s2.json"],
                   belief=["rules/mlp_K3.json", "emb/belief_mlp_K3_s1.json", "emb/belief_mlp_K3_s2.json"], tag="mlp_K3"),
    "Attn K3": dict(none=["attn/attn_K3.json", "rep/attn_K3_s1.json", "rep/attn_K3_s2.json"],
                    belief=["rules/attn_K3.json", "lead/belief_attn_K3_s1.json", "lead/belief_attn_K3_s2.json"], tag="attn_K3"),
    "Attn K8": dict(none=["attn/attn_K8.json", "rep/attn_K8_s1.json", "rep/attn_K8_s2.json"],
                    belief=["rules/attn_K8.json", "emb/belief_attn_K8_s1.json", "emb/belief_attn_K8_s2.json"], tag="attn_K8"),
    "q0.75 K3": dict(none=["rep/attn_q0.75_K3_s0.json", "lead/base_attn_q0.75_K3_s1.json", "lead/base_attn_q0.75_K3_s2.json"],
                     belief=["rules/attn_q0.75_K3.json", "lead/belief_attn_q0.75_K3_s1.json", "lead/belief_attn_q0.75_K3_s2.json"], tag="attn_q0.75_K3"),
    "Perfect K8": dict(none=["attn/attn_oracle_K8.json", "rep/attn_oracle_K8_s1.json", "rep/attn_oracle_K8_s2.json"],
                       belief=["rules/attn_oracle_K8.json", "lead/belief_attn_oracle_K8_s1.json", "lead/belief_attn_oracle_K8_s2.json"], tag="attn_oracle_K8"),
    "Perfect K12": dict(none=["attn/attn_oracle_K12.json", "rep/attn_oracle_K12_s1.json", "rep/attn_oracle_K12_s2.json"],
                        belief=["rules/attn_oracle_K12.json", "lead/belief_attn_oracle_K12_s1.json", "lead/belief_attn_oracle_K12_s2.json"], tag="attn_oracle_K12"),
}


def runs(files, m):
    out = []
    for f in files:
        f = R + f
        if os.path.exists(f) and m in json.load(open(f))["methods"]:
            d = json.load(open(f))["methods"][m]
            out.append((np.array(d["final"])[:, 1], np.array(d["curve"])[..., 1].mean()))
    return out


summ = {}
for lab, c in CFG.items():
    t = c["tag"]
    rows = {"none": runs(c["none"], "none"), "TCHR": runs(c["none"], "consistent"),
            "borrow_gate": runs([f"lead/bg_{t}_s{s}.json" for s in range(3)], "borrow_gate"),
            "emb2": runs([f"lead/e2_{t}_s{s}.json" for s in range(3)], "emb"),
            "belief": runs(c["belief"], "belief")}
    summ[lab] = {}
    line = f"{lab:12s}"
    for k, v in rows.items():
        if not v:
            line += f" {k}: --   "; continue
        pool = np.concatenate([x for x, _ in v])
        rm = [float(x.mean()) for x, _ in v]
        au = [float(a) for _, a in v]
        summ[lab][k] = dict(runs=rm, auc=au, pooled=float(pool.mean()), se=float(pool.std(ddof=1) / np.sqrt(len(pool))))
        line += f" | {k} {pool.mean():.3f}±{summ[lab][k]['se']:.3f} [{min(rm):.2f}-{max(rm):.2f}] auc {np.mean(au):.3f} (n={len(v)})"
    print(line)
json.dump(summ, open(R + "lead/summary.json", "w"), indent=1)


# ---- paper table: final success (success averaged over training), pooled; standard relabeling from the same files
LAB = {"MLP K3": "MLP, learned, $K{=}3$", "Attn K3": "Attn., learned, $K{=}3$", "Attn K8": "Attn., learned, $K{=}8$",
       "q0.75 K3": "Attn., $q{=}0.75$, $K{=}3$", "Perfect K8": "Attn., perfect, $K{=}8$",
       "Perfect K12": "Attn., perfect, $K{=}12$"}
rows = []
for lab, c in CFG.items():
    std = runs(c["none"], "naive")
    summ[lab]["standard"] = dict(pooled=float(np.concatenate([x for x, _ in std]).mean()), auc=[float(a) for _, a in std],
                                 runs=[float(x.mean()) for x, _ in std])
    order = ["none", "standard", "TCHR", "borrow_gate"]   # realistic replay rules only
    best = max(order, key=lambda k: summ[lab][k]["pooled"])
    cell = lambda k: ((r"\textbf{%.2f}" if k == best else "%.2f") % summ[lab][k]["pooled"]
                      + " (%.2f)%s" % (np.mean(summ[lab][k]["auc"]), "$^1$" if len(summ[lab][k]["runs"]) == 1 else ""))
    rows.append(LAB[lab] + " & " + " & ".join(cell(k) for k in order) + r"\\")
open("../paper/figures/fixes_table.tex", "w").write("\n".join(rows) + "\n")
json.dump(summ, open(R + "lead/summary.json", "w"), indent=1)
