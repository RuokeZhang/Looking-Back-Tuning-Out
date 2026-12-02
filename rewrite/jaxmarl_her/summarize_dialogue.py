"""Summarise results/dialogue/*.json: markdown table to stdout, LaTeX table and macros for the paper.

Usage: python summarize_dialogue.py [--tex ../paper/figures]
"""
import argparse, glob, json, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--dir", default="results/dialogue")
p.add_argument("--tex", default="")
a = p.parse_args()

NAMES = {"none": "None", "naive": "Standard", "tchr_s": "TCHR-speaker", "tchr_full": "Full", "mask": "Mask"}
ORDER = ["ask_K3_R1", "ask_K3_R3", "ask_K8_R1", "ask_K8_R3", "list_K3_R3", "list_K8_R3",
         "oracle_ask_K3_R3", "oracle_ask_K8_R3", "learned_K3_R3", "learned_K8_R3",
         "own_ask_K3_R3", "own_ask_K8_R3", "own_oracle_ask_K3_R3", "own_oracle_ask_K8_R3"]


def load(name):
    f = os.path.join(a.dir, name + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def stats(m):
    f, mi, c = np.array(m["final"]), np.array(m["mi"]), np.array(m["curve"])
    n = len(f)
    se = lambda x: x.std() / np.sqrt(n)
    return dict(succ=f[:, 1].mean(), succ_se=se(f[:, 1]), use=(f[:, 1] - f[:, 3]).mean(), use_se=se(f[:, 1] - f[:, 3]),
                IGS=mi[:, -1, 0].mean(), IKS=mi[:, -1, 1].mean(), IGL=mi[:, -1, 2].mean(), IKL=mi[:, -1, 3].mean(),
                inc=mi[:, -1, 4].mean(), auc=c[..., 1].mean(), auc_se=se(c[..., 1].mean(1)),
                cf=(f[:, 4].mean(), f[:, 5].mean()), mid=(f[:, 6].mean(), f[:, 7].mean()),
                swap=(f[:, 8].mean(), f[:, 9].mean()), resp=f[:, 10].mean(), n=n)


rows, macros, tex = [], [], []
print("| config | rule | success | msg use | AUC | I(G;S) | I(K;S) | I(K;L_R) | incoh. | cf f/s | mid f/s | swap f/s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for cfg in ORDER:
    d = load(cfg)
    if d is None:
        continue
    for m, v in d["methods"].items():
        s = stats(v)
        print(f"| {cfg} | {NAMES[m]} | {s['succ']:.3f} ± {s['succ_se']:.3f} | {s['use']:.3f} | {s['auc']:.3f} | "
              f"{s['IGS']:.2f} | {s['IKS']:.2f} | {s['IKL']:.2f} | {s['inc']:.2f} | {s['cf'][0]:.2f}/{s['cf'][1]:.2f} | "
              f"{s['mid'][0]:.2f}/{s['mid'][1]:.2f} | {s['swap'][0]:.2f}/{s['swap'][1]:.2f} |")
        key = cfg.replace("_", "").replace("oracle", "Oracle").replace("own", "Own").replace("ask", "Ask").replace("list", "List").replace("learned", "Learned").replace("K3", "Three").replace("K8", "Eight").replace("R1", "One").replace("R3", "Three")
        mk = {"none": "None", "naive": "Naive", "tchr_s": "Spk", "tchr_full": "Full", "mask": "Mask"}[m]
        macros += [f"\\newcommand{{\\Dlg{key}{mk}}}{{{s['succ']:.3f}}}",
                   f"\\newcommand{{\\DlgUse{key}{mk}}}{{{s['use']:.3f}}}",
                   f"\\newcommand{{\\DlgAUC{key}{mk}}}{{{s['auc']:.3f}}}",
                   f"\\newcommand{{\\DlgIKS{key}{mk}}}{{{s['IKS']:.2f}}}",
                   f"\\newcommand{{\\DlgInc{key}{mk}}}{{{s['inc']:.2f}}}"]

# pooled over the two seed sets where a second one exists (TCHR-speaker vs full, K=3, R=3)
print("\n| config (all seed sets) | rule | seeds | success | msg use | AUC | per-set success |\n|---|---|---|---|---|---|---|")
for cfg in ["ask_K3_R3", "list_K3_R3"]:
    sets = [load(cfg)] + [load(f"{cfg}_seed{i}") for i in range(1, 10)]
    sets = [d for d in sets if d is not None]
    if len(sets) < 2:
        continue
    for m in ["tchr_s", "tchr_full"]:
        f = np.array(sum((d["methods"][m]["final"] for d in sets), []))
        c = np.array(sum((d["methods"][m]["curve"] for d in sets), []))
        per = " / ".join(f"{np.array(d['methods'][m]['final'])[:, 1].mean():.3f}" for d in sets)
        se = lambda x: x.std() / np.sqrt(len(x))
        u = f[:, 1] - f[:, 3]
        print(f"| {cfg} | {NAMES[m]} | {len(f)} | {f[:, 1].mean():.3f} ± {se(f[:, 1]):.3f} | {u.mean():.3f} ± {se(u):.3f} | "
              f"{c[..., 1].mean():.3f} | {per} |")
        key = "Ask" if cfg.startswith("ask") else "List"
        mk = {"tchr_s": "Spk", "tchr_full": "Full"}[m]
        macros += [f"\\newcommand{{\\DlgPool{key}{mk}}}{{{f[:, 1].mean():.3f}}}",
                   f"\\newcommand{{\\DlgPoolSE{key}{mk}}}{{{se(f[:, 1]):.3f}}}",
                   f"\\newcommand{{\\DlgPoolUse{key}{mk}}}{{{u.mean():.3f}}}"]

NOISE = 0.08  # gap between independent 32-seed runs of one algorithm (DIALOGUE_NOTES.md); bold all within it of the best

if a.tex:
    def cell(cfg, m, best):
        d = load(cfg)
        if d is None or m not in d["methods"]:
            return "--"
        s = stats(d["methods"][m])
        x = f"{s['succ']:.3f} ({s['use']:.3f})"
        return f"\\textbf{{{x}}}" if best else x

    lab = {"own_ask": "Own view", "own_oracle_ask": "Own view, perfect spk.", "ask": "Responsive", "list": "Non-responsive", "oracle_ask": "Resp., perfect spk.", "learned": "Learned words"}
    for cfg in ORDER:
        d = load(cfg)
        if d is None:
            continue
        kind, K, Rr = cfg.rsplit("_", 2)
        ms = ["none", "naive", "tchr_s", "tchr_full", "mask"]
        succ = {m: stats(d["methods"][m])["succ"] for m in ms if m in d["methods"]}
        b = max(succ, key=succ.get)
        tex.append(f"{lab[kind]} & {K[1:]} & {Rr[1:]} & " + " & ".join(cell(cfg, m, succ.get(m, -1) >= succ[b] - NOISE) for m in ms) + r"\\")
    open(os.path.join(a.tex, "dialogue_table.tex"), "w").write("\n".join(tex) + "\n")
    main = [("ask_K3_R1", "Learned, whole, $R{=}1$", 3), ("ask_K3_R3", "Learned, whole", 3),
            ("oracle_ask_K3_R3", "Perfect, whole", 3), ("own_oracle_ask_K3_R3", "Perfect, own words", 3),
            ("oracle_ask_K8_R3", "Perfect, whole", 8), ("own_oracle_ask_K8_R3", "Perfect, own words", 8)]
    rows = []
    for cfg, lab, K in main:
        d = load(cfg)
        if d is None:
            continue
        ms = ["none", "naive", "tchr_s", "tchr_full"]
        st = {m: stats(d["methods"][m]) for m in ms}
        b = max(ms, key=lambda m: st[m]["succ"])
        fmt = lambda m: (f"\\textbf{{{st[m]['succ']:.2f}}}" if st[m]["succ"] >= st[b]["succ"] - NOISE else f"{st[m]['succ']:.2f}")
        rows.append(f"{lab} & {K} & " + " & ".join(fmt(m) for m in ms) + r"\\")
    open(os.path.join(a.tex, "dialogue_main_table.tex"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(a.tex, "dialogue_numbers.tex"), "w").write("\n".join(macros) + "\n")
