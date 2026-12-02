"""Figures and tables for the communication-trap analysis (her_slk.py outputs). Usage: python make_trap_figures.py <outdir>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "../paper/figures"
R = "results"
COL = {"none": "#2a78d6", "naive": "#eb6834", "consistent": "#1baf7a", "regen": "#6b6a64", "naive_regen": "#eda100"}
LABEL = {"none": "No relabeling", "naive": "Standard HER", "consistent": "TCHR (ours)",
         "regen": "Staleness correction (A&D)", "naive_regen": "Standard HER + A&D"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})


def load(path):
    f = os.path.join(R, path)
    return json.load(open(f)) if os.path.exists(f) else None


def mse(x):
    x = np.asarray(x)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def band(ax, x, Y, m, label=True):
    mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(Y.shape[0])
    ax.plot(x, mu, color=COL[m], lw=1.8, label=LABEL[m] if label else None)
    ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)


def fig_mechanism():
    res = load("K3_sparse_mech.json") or load("K3_sparse_all.json")
    if not res:
        return
    ms = ["none", "naive", "consistent"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75), gridspec_kw=dict(wspace=0.45))
    titles = [r"$I(G;M)$: speaker channel", r"$I(K;M)$: replay", r"$I(Z;M)$: listener grounding", "message use"]
    for m in ms:
        d = res["methods"][m]
        MI = np.array(d["mi"])                      # [seeds, 20, 2 or 3]
        C = np.array(d["curve"])
        x = np.linspace(0.5, 10, MI.shape[1])
        for j in range(3):
            if j < MI.shape[2]:
                band(axes[j], x, MI[:, :, j], m, label=(j == 0))
        band(axes[3], x, C[:, :, 1] - C[:, :, 3], m, label=False)
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=7.5, color=INK)
        ax.set_xlabel("env steps (M)")
        ax.yaxis.grid(True, color=GRID, lw=0.5)
    axes[0].set_ylabel("bits")
    axes[3].set_ylabel("success gap")
    for j in range(3):
        axes[j].set_ylim(-0.05, np.log2(3) + 0.1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.32))
    fig.savefig(os.path.join(OUT, "mechanism.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_dictionary():
    """Replay co-occurrence p(K | M) the listener trains on, at 25% and at the end of training."""
    res = load("K3_sparse_mech.json") or load("K3_sparse_all.json")
    if not res or "cooc" not in res["methods"]["naive"]:
        return
    fig, axes = plt.subplots(1, 4, figsize=(5.6, 1.6), gridspec_kw=dict(wspace=0.3))
    k = 0
    for m in ["naive", "consistent"]:
        Cc = np.array(res["methods"][m]["cooc"])          # [seeds, 20, 2, K, K]; [:, :, 1] = (K, M) trained
        if Cc.ndim == 4:                                   # old files stored seed-summed matrices: cannot align
            return
        for w, wl in ((4, "25%"), (19, "end")):
            acc = np.zeros(Cc.shape[-2:])
            for s_ in range(Cc.shape[0]):
                G, Mx = Cc[s_, w, 0], Cc[s_, w, 1]          # rows goal, cols message
                order = np.argsort(np.argmax(G, 0))        # each seed's words, ordered by the goal they name
                Ps = Mx[:, order] / np.maximum(Mx[:, order].sum(0, keepdims=True), 1)
                acc += Ps
            P = acc / Cc.shape[0]                          # seed-averaged p(K | M), words aligned to goals
            ax = axes[k]
            ax.imshow(P, vmin=0, vmax=1, cmap="Blues")
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if P[i, j] > 0.55 else INK)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{'Standard' if m == 'naive' else 'TCHR'}, {wl}", fontsize=7, color=INK)
            if k == 0:
                ax.set_ylabel("reward goal $K$")
            ax.set_xlabel("message $M$")
            k += 1
    fig.savefig(os.path.join(OUT, "dictionary.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_ratio_fine():
    rs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.6), gridspec_kw=dict(wspace=0.55))
    base = load("K3_sparse_all.json")
    for m in ["naive", "consistent"]:
        xs, s_, u_ = [], [], []
        for r in rs:
            d = load(f"trap/ratio_{r}.json")
            if not d:
                continue
            F = np.array(d["methods"][m]["final"])
            xs.append(r); s_.append(mse(F[:, 1])); u_.append(mse(F[:, 1] - F[:, 3]))
        if base:                                       # rho = 0 is no relabeling
            F = np.array(base["methods"]["none"]["final"])
            xs = [0.0] + xs; s_ = [mse(F[:, 1])] + s_; u_ = [mse(F[:, 1] - F[:, 3])] + u_
        if not xs:
            continue
        for ax, v in zip(axes, (s_, u_)):
            mu, se = map(np.array, zip(*v))
            ax.errorbar(xs, mu, yerr=se, color=COL[m], lw=1.6, marker="o", ms=3, capsize=1.5, label=LABEL[m])
    axes[0].set_ylabel("success"); axes[1].set_ylabel("message use")
    for ax in axes:
        ax.set_xlabel(r"relabel ratio $\rho$"); ax.yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.25))
    fig.savefig(os.path.join(OUT, "ratio_fine.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_phase():
    qs, rs = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.2, 0.4, 0.6, 0.8]
    have = False
    grids = {}
    for m in ["naive", "consistent"]:
        G = np.full((len(qs), len(rs)), np.nan)
        for i, q in enumerate(qs):
            d0 = load(f"trap/phase_q{q}_none.json")
            if d0:
                F = np.array(d0["methods"]["none"]["final"]); G[i, 0] = (F[:, 1] - F[:, 3]).mean(); have = True
            for j, r in enumerate(rs[1:], 1):
                d = load(f"trap/phase_q{q}_r{r}.json")
                if d:
                    F = np.array(d["methods"][m]["final"]); G[i, j] = (F[:, 1] - F[:, 3]).mean()
        grids[m] = G
    if not have:
        return
    vmax = np.nanmax([np.nanmax(g) for g in grids.values()])
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), gridspec_kw=dict(wspace=0.15))
    for ax, m in zip(axes, ["naive", "consistent"]):
        G = grids[m]
        ax.imshow(G, origin="lower", cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(qs)):
            for j in range(len(rs)):
                if not np.isnan(G[i, j]):
                    ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if G[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(rs))); ax.set_xticklabels([f"{r:g}" for r in rs])
        ax.set_yticks(range(len(qs))); ax.set_yticklabels([f"{q:g}" for q in qs] if m == "naive" else [])
        ax.set_xlabel(r"relabel ratio $\rho$")
        ax.set_title("Standard HER" if m == "naive" else "TCHR", fontsize=7.5, color=INK)
    axes[0].set_ylabel("speaker accuracy $q$")
    fig.savefig(os.path.join(OUT, "phase.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_switch():
    runs = [("switch_none_to_none.json", "none", "none → none"),
            ("switch_none_to_naive.json", "naive", "none → standard HER"),
            ("switch_none_to_consistent.json", "consistent", "none → TCHR")]
    rec = load("trap/switch_naive_to_consistent.json")
    if not any(load("trap/" + f) for f, _, _ in runs) and not rec:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7), gridspec_kw=dict(wspace=0.5))
    for f, m, lab in runs:
        d = load("trap/" + f)
        if not d:
            continue
        C = np.array(d["methods"]["none"]["curve"])
        x = np.linspace(1, 20, C.shape[1])
        for ax, Y in zip(axes, (C[:, :, 1], C[:, :, 1] - C[:, :, 3])):
            mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(Y.shape[0])
            ax.plot(x, mu, color=COL[m], lw=1.6, label=lab); ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)
    if rec:
        C = np.array(rec["methods"]["naive"]["curve"])
        x = np.linspace(1, 20, C.shape[1])
        for ax, Y in zip(axes, (C[:, :, 1], C[:, :, 1] - C[:, :, 3])):
            mu = Y.mean(0)
            ax.plot(x, mu, color=COL["naive_regen"], lw=1.6, ls="--", label="standard → TCHR")
    for ax, yl in zip(axes, ("success", "message use")):
        ax.axvline(10, color=MUTED, lw=0.6, ls=":")
        ax.set_xlabel("env steps (M)"); ax.set_ylabel(yl); ax.yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.38))
    fig.savefig(os.path.join(OUT, "switch.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_scaling():
    ks = [3, 5, 8, 12]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7), gridspec_kw=dict(wspace=0.5))
    any_ = False
    for m in ["none", "naive", "consistent", "regen"]:
        xs, s_, u_ = [], [], []
        for k in ks:
            d = load("K3_sparse_all.json") if k == 3 else load(f"K{k}_sparse.json")
            if not d or m not in d["methods"]:
                continue
            F = np.array(d["methods"][m]["final"])
            xs.append(k); s_.append(mse(F[:, 1])); u_.append(mse(F[:, 1] - F[:, 3]))
        if not xs:
            continue
        any_ = True
        for ax, v in zip(axes, (s_, u_)):
            mu, se = map(np.array, zip(*v))
            ax.errorbar(xs, mu, yerr=se, color=COL[m], lw=1.6, marker="o", ms=3, capsize=1.5, label=LABEL[m])
    if not any_:
        return
    kk = np.linspace(3, 12, 50)
    axes[0].plot(kk, 1 / kk, color=MUTED, lw=0.8, ls="--", label="$1/K$")
    for ax, yl in zip(axes, ("success", "message use")):
        ax.set_xlabel("number of goals $K$"); ax.set_ylabel(yl); ax.set_xticks(ks); ax.yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.4))
    fig.savefig(os.path.join(OUT, "scaling.pdf"), bbox_inches="tight")
    plt.close(fig)


def tables():
    out = []
    SHORT = {"none": "None", "regen": "A\\&D refresh", "naive": "Standard", "naive_regen": "Standard + A\\&D",
             "consistent": "TCHR"}
    for f, rw, col in (("K3_sparse_all.json", "sparse", 1), ("K3_dense_all.json", "dense", 0)):
        d = load(f)
        if not d:
            continue
        for m in ["none", "regen", "naive", "naive_regen", "consistent"]:
            if m not in d["methods"]:
                continue
            F = np.array(d["methods"][m]["final"]); MI = np.array(d["methods"][m]["mi"])
            mu, se = mse(F[:, col]); u = (F[:, col] - F[:, col + 2]).mean()
            fmt = (lambda x: f"{x:.3f}") if col == 1 else (lambda x: f"{x:.1f}")
            first = m == "none"
            out.append(f"{rw if first else ''} & {SHORT[m]} & ${fmt(mu)} \\pm {fmt(se)}$ & ${fmt(u)}$ & "
                       f"${MI[:, -1, 1].mean():.2f}$ \\\\")
        out.append("\\midrule")
    if out:
        open(os.path.join(OUT, "staleness_table.tex"), "w").write("\n".join(out[:-1]) + "\n")
    rows = []
    for k in [3, 5, 8, 12]:
        d = load("K3_sparse_all.json") if k == 3 else load(f"K{k}_sparse.json")
        if not d:
            continue
        cells = []
        for m in ["none", "naive", "consistent"]:
            F = np.array(d["methods"][m]["final"]); mu, se = mse(F[:, 1])
            cells.append(f"${mu:.3f} \\pm {se:.3f}$")
        rows.append(f"{k} & " + " & ".join(cells) + f" & ${1 / k:.3f}$ \\\\")
    if rows:
        open(os.path.join(OUT, "scaling_table.tex"), "w").write("\n".join(rows) + "\n")


os.makedirs(OUT, exist_ok=True)
for fn in (fig_mechanism, fig_dictionary, fig_ratio_fine, fig_phase, fig_switch, fig_scaling, tables):
    fn()
print("trap figures:", sorted(f for f in os.listdir(OUT) if f.split(".")[0] in
      ("mechanism", "dictionary", "ratio_fine", "phase", "switch", "scaling", "staleness_table", "scaling_table")))
