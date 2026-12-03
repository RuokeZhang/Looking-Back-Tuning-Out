"""Aggregate results/*.json into summary.json, a markdown table and a figure."""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
runs = defaultdict(list)
for f in glob.glob(os.path.join(here, "results", "*.json")):
    r = json.load(open(f))
    A = r["args"]
    rho = 0.0 if A["rule"] == "none" else A["rho"]
    runs[(A["rule"], rho, A["q"], A["tau"])].append(r)

KEYS = ["acc_true", "acc_shuf", "hint_use", "hint_use_sampled", "cf_follow", "cf_stay", "I_KM"]


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


summary = []
for (rule, rho, q, tau), rs in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][3], kv[0][1], kv[0][0])):
    row = {"rule": rule, "rho": rho, "q": q, "tau": tau, "n": len(rs)}
    for k in KEYS:
        row[k] = ms([r["final"][k] for r in rs])
    # seeds whose final hint use exceeds 0.05 (i.e. a protocol formed)
    row["frac_listening"] = float(np.mean([r["final"]["hint_use"] > 0.05 for r in rs]))
    row["default_ops"] = np.mean([r["final"]["answer_is_op"] for r in rs], 0).round(2).tolist()
    summary.append(row)
json.dump(summary, open(os.path.join(here, "summary.json"), "w"), indent=1)

lines = ["| rule | rho | q | tau | n | accuracy | hint use | hint use (sampled) | follow | stay | I(K;M) bits | seeds listening |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
f = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}"
for r in summary:
    lines.append(f"| {r['rule']} | {r['rho']} | {r['q']} | {r['tau']} | {r['n']} | {f(r['acc_true'])} | {f(r['hint_use'])} | "
                 f"{f(r['hint_use_sampled'])} | {f(r['cf_follow'])} | {f(r['cf_stay'])} | {r['I_KM'][0]:.2f} | "
                 f"{r['frac_listening']:.2f} |")
open(os.path.join(here, "summary_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# figure: (a) hint use over training at rho=0.8, q=1, tau=1; (b) final hint use vs rho; (c) I(K;M) over training
col = {"none": "#7f7f7f", "standard": "#d62728", "tchr": "#1f77b4"}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for rule in ["none", "standard", "tchr"]:
    key = (rule, 0.0 if rule == "none" else 0.8, 1.0, 1.0)
    if key not in runs:
        continue
    rs = runs[key]
    x = np.array([e["rollouts"] for e in rs[0]["log"]]) / 1e6
    for j, (m, a_) in enumerate([("hint_use", ax[0]), ("I_KM", ax[2])]):
        Y = np.array([[e[m] for e in r["log"]] for r in rs])
        mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(len(rs))
        a_.plot(x, mu, color=col[rule], label={"none": "None", "standard": "Standard", "tchr": "TCHR"}.get(rule, rule))
        a_.fill_between(x, mu - se, mu + se, color=col[rule], alpha=0.25)
ax[0].set(xlabel="sampled answers (M)", ylabel="hint use (true − shuffled acc.)", title="ρ=0.8, q=1, τ=1")
ax[2].set(xlabel="sampled answers (M)", ylabel="I(K;M) in training samples (bits)", title="replay information")
ax[0].legend()
for rule in ["standard", "tchr"]:
    pts = sorted((k[1], ms([r["final"]["hint_use"] for r in rs])) for k, rs in runs.items()
                 if k[0] == rule and k[2] == 1.0 and k[3] == 1.0)
    if pts:
        xs = [p_[0] for p_ in pts]
        mu = np.array([p_[1][0] for p_ in pts]); se = np.array([p_[1][1] for p_ in pts])
        ax[1].errorbar(xs, mu, se, color=col[rule], marker="o", label={"none": "None", "standard": "Standard", "tchr": "TCHR"}.get(rule, rule), capsize=3)
k0 = ("none", 0.0, 1.0, 1.0)
if k0 in runs:
    ax[1].axhline(ms([r["final"]["hint_use"] for r in runs[k0]])[0], color=col["none"], ls="--", label="None")
ax[1].set(xlabel="relabeling ratio ρ", ylabel="final hint use", title="q=1, τ=1")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(here, "pilot.png"), dpi=150)
fig.savefig(os.path.join(here, "pilot.pdf"))

# ---- pretrained LM pilot (lm_results/*.json) ----
lm = defaultdict(list)
for fn in glob.glob(os.path.join(here, "lm_results", "*.json")):
    r = json.load(open(fn))
    lm[(r["args"]["hints"], r["args"]["rule"])].append(r)
if lm:
    L = ["| hints | rule | n | acc at start | accuracy | hint use at start | hint use | follow | stay |",
         "|---|---|---|---|---|---|---|---|---|"]
    lm_summary = []
    for (h, rule), rs in sorted(lm.items()):
        row = {"hints": h, "rule": rule, "n": len(rs)}
        for k in ["acc_true", "hint_use", "cf_follow", "cf_stay"]:
            row[k] = ms([r["final"][k] for r in rs])
            row[k + "_start"] = ms([r["log"][0][k] for r in rs])
        lm_summary.append(row)
        L.append(f"| {h} | {rule} | {len(rs)} | {f(row['acc_true_start'])} | {f(row['acc_true'])} | "
                 f"{f(row['hint_use_start'])} | {f(row['hint_use'])} | {f(row['cf_follow'])} | {f(row['cf_stay'])} |")
    json.dump(lm_summary, open(os.path.join(here, "lm_summary.json"), "w"), indent=1)
    open(os.path.join(here, "lm_summary_table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for i, h in enumerate(["code", "natural"]):
        for rule in ["none", "standard", "tchr"]:
            rs = lm.get((h, rule))
            if not rs:
                continue
            x = np.array([e["rollouts"] for e in rs[0]["log"]]) / 1e3
            Y = np.array([[e["hint_use"] for e in r["log"]] for r in rs])
            mu = Y.mean(0); se = Y.std(0, ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else 0 * mu
            ax[i].plot(x, mu, color=col[rule], label=rule)
            ax[i].fill_between(x, mu - se, mu + se, color=col[rule], alpha=0.25)
        ax[i].set(xlabel="sampled answers (k)", ylabel="hint use", title=f"SmolLM2-360M + LoRA, {h} hints")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(here, "lm_pilot.png"), dpi=150)
