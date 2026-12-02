"""Plot the exact two-stage guarantee and the separate, empirical pendulum comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
sequential = json.loads((folder / "sequential_results.json").read_text())
pendulum = json.loads((folder / "pendulum_stationary.json").read_text())
fig, (coverage, returns) = plt.subplots(1, 2, figsize=(8.8, 3.05), layout="constrained")
counts = np.arange(1, 65)
for copies, color in [(1, "#a95639"), (4, "#087662")]:
    first = (1 - 2.**(-copies))/8
    second = 3/8
    prob = 1 - (1-first)**counts - (1-second)**counts + (1-first-second)**counts
    coverage.plot(counts, 100*prob, color=color, lw=2, label=f"{copies} future draw" + ("s" if copies > 1 else ""))
    rows = [row for row in sequential["finite"] if row["mode"] == "future" and row["k"] == copies]
    coverage.scatter([r["n"] for r in rows], [100*r["help"][2] for r in rows],
                     marker="o", facecolor="white", edgecolor=color, s=31, zorder=4)
coverage.set(xlim=(0, 66), ylim=(-2, 103), xlabel="Independent logging trajectories", ylabel="Probability of a strict gain (%)")
coverage.legend(frameon=False, fontsize=8, loc="lower right")
coverage.set_title("A   Two-stage coordination", fontsize=11, fontweight="bold", loc="left")
methods = ["HER_anti", "HER_independent","HER_coupled","ordinary_independent"]
labels = ["Opposite pairing","Independent HER","Curvature pairing","Ordinary replay"]
for trial in pendulum["trials"]:
    values = [1e4*trial["rows"]["hanging"][m]["gains"]["0.15"]["mean"] for m in methods]
    returns.plot(range(4), values, color="#adbac0", lw=.75, alpha=.68)
means = [1e4*pendulum["summary"]["hanging"][m]["0.15"]["mean"] for m in methods]
returns.plot(range(4), means, color="#275468", lw=2.2, marker="o", ms=5)
returns.axhline(0, lw=.7, color="#293338")
returns.set(xticks=range(4), xticklabels=[s.replace(" ", "\n", 1) for s in labels], ylabel="Change in original return (×10⁻⁴)", xlim=(-.18,3.18))
returns.set_title("B   Pendulum near the hanging equilibrium", fontsize=11, fontweight="bold", loc="left")
for ax in (coverage, returns):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=8)
for ext in ("png","pdf"):
    fig.savefig(folder / f"coverage_pendulum.{ext}", dpi=190)
