"""Plot within-seed effects on final success and on the cost of shuffling messages."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    labels = [
        ("canon_none", "none", "Canonical originals, HER off"),
        ("canon", "canon_rel", "Canonical originals, HER on"),
        ("canon_rel", "consistent", "Canonical vs sampled relabels"),
        ("canon", "none", "Full rule vs no HER"),
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 3.8), layout="constrained")
    seeds = len(results["seed_keys"])
    offsets = np.linspace(-0.13, 0.13, seeds) if seeds > 1 else [0]
    for row, (treatment, control, _) in enumerate(labels):
        left, right = (results["methods"][name] for name in (treatment, control))
        assert left["cols"] == right["cols"]
        columns = left["cols"]
        difference = 100 * (np.array(left["final"]) - np.array(right["final"]))
        success = difference[:, columns.index("success")]
        use = success - difference[:, columns.index("success_shuffled")]
        curves = np.array(left["curve"]) - np.array(right["curve"])
        average_training_success = 100 * curves[:, :, columns.index("success")].mean()
        assert len(success) == seeds
        for axis, values in zip(axes, (success, use)):
            axis.scatter(values, row + np.asarray(offsets), s=16, color="#4478a1", alpha=0.72)
            axis.scatter(values.mean(), row, color="#992d20", marker="D", s=36, zorder=3)
        per_seed = ", ".join(f"{value:+.1f}" for value in success)
        print(f"{treatment} - {control}: success {success.mean():+.2f} pp, "
              f"message use {use.mean():+.2f} pp, average training success "
              f"{average_training_success:+.2f} pp, per-seed success [{per_seed}]")
    axes[0].set_yticks(range(len(labels)), [label for _, _, label in labels])
    axes[0].invert_yaxis()
    for axis, title in zip(axes, ("Final success", "Success lost when messages are shuffled")):
        axis.set_title(title, fontsize=10)
        axis.axvline(0, lw=1, color="#888888", zorder=0)
        axis.set_xlabel("Paired difference (percentage points)")
        axis.spines[["right", "top"]].set_visible(False)
    steps = int(results["args"]["timesteps"])
    goals = results["args"]["k"]
    fig.suptitle(f"Attention listener with {goals} goals · {seeds} seeds · {steps:,} steps per seed\n"
                 "Blue dots show individual seeds and red diamonds show their mean", fontsize=12)
    fig.savefig(args.figure, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
