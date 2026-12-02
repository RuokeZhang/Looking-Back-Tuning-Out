"""Figure for the multi-turn dialogue experiments: success and message use per replay rule (results/dialogue)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUT = "results/dialogue", "../paper/figures"
RULES = ["none", "naive", "tchr_s", "tchr_full", "mask"]
LABEL = {"none": "None", "naive": "Standard", "tchr_s": "TCHR-speaker", "tchr_full": "Full dialogue", "mask": "Mask"}
COL = {"none": "#2a78d6", "naive": "#eb6834", "tchr_full": "#1baf7a", "tchr_s": "#eda100", "mask": "#e87ba4"}
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
GROUPS = [("Listener reads the whole dialogue", [("ask_K3_R1", "K=3\nR=1"), ("ask_K3_R3", "K=3\nR=3"),
                                                ("ask_K8_R1", "K=8\nR=1"), ("ask_K8_R3", "K=8\nR=3")]),
          ("Listener reads only its own words", [("own_ask_K3_R3", "K=3\nR=3"), ("own_ask_K8_R3", "K=8\nR=3"),
                                                 ("own_oracle_ask_K3_R3", "K=3, R=3\nperfect spk."),
                                                 ("own_oracle_ask_K8_R3", "K=8, R=3\nperfect spk.")])]


def load(c):
    f = os.path.join(D, c + ".json")
    return json.load(open(f))["methods"] if os.path.exists(f) else None


fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), gridspec_kw=dict(width_ratios=[1, 1]), sharey="row")
for j, (title, cfgs) in enumerate(GROUPS):
    for i, (metric, yl) in enumerate([("success", "success"), ("use", "message use")]):
        ax = axes[i, j]
        w = 0.16
        for g, (c, lab) in enumerate(cfgs):
            d = load(c)
            if d is None:
                continue
            for r, m in enumerate(RULES):
                if m not in d:
                    continue
                f = np.array(d[m]["final"])
                v = f[:, 1] if metric == "success" else f[:, 1] - f[:, 3]
                x = g + (r - 2) * w
                ax.bar(x, v.mean(), w * 0.88, color=COL[m], label=LABEL[m] if (g == 0 and i == 0 and j == 0) else None)
                ax.errorbar(x, v.mean(), v.std() / np.sqrt(len(v)), color=INK, lw=0.7, capsize=0)
            if metric == "success":
                K = int(c.split("_K")[1].split("_")[0])
                ax.plot([g - 0.45, g + 0.45], [1 / K, 1 / K], color=MUTED, lw=0.7, ls="--")
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([l for _, l in cfgs] if i == 1 else [], fontsize=6.5)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel(yl)
        if i == 0:
            ax.set_title(title, fontsize=7.5, color=INK)
fig.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(OUT, "dialogue.pdf"), bbox_inches="tight")
fig.savefig("results/dialogue/dialogue.png", dpi=150, bbox_inches="tight")
print("wrote", os.path.join(OUT, "dialogue.pdf"))
