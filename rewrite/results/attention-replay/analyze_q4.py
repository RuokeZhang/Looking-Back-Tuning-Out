"""Summarize paired fixed-speaker runs and plot learning curves and final differences."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    result = json.loads(args.input.read_text())
    settings = result["args"]
    methods = result["methods"]
    labels = {"none": "No HER", "consistent": "Sampled TCHR",
              "canon_rel": "Canonical, relabeled only", "canon": "Canonical, all"}
    seeds = len(result["seed_keys"])
    assert seeds == len({tuple(key) for key in result["seed_keys"]})
    success = {}
    draws = np.random.default_rng(20261202).integers(seeds, size=(100_000, seeds))
    fig, (learning, paired) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained",
                                          gridspec_kw={"width_ratios": [1.4, 1]})
    print("rule | final success % | shuffled % | mean training success % | last-window replay label/word mismatch %")
    channel_reference = None
    for name, label in labels.items():
        entry = methods[name]
        columns = entry["cols"]
        final = np.asarray(entry["final"])
        curves = np.asarray(entry["curve"])
        assert final.shape[0] == curves.shape[0] == seeds
        emitted = columns.index("emitted_message_matches_original_goal")
        observed_channel = np.column_stack((curves[:, :, emitted], final[:, emitted]))
        if channel_reference is None:
            channel_reference = observed_channel
        else:
            np.testing.assert_array_equal(channel_reference, observed_channel)
        success[name] = 100 * final[:, columns.index("success")]
        shuffled = 100 * final[:, columns.index("success_shuffled")]
        training = 100 * curves[:, :, columns.index("success")]
        counts = np.asarray(entry["cooc"])[:, -1, 1]
        mismatch = 100 * (1 - counts.trace(axis1=1, axis2=2) / counts.sum(axis=(1, 2)))
        print(f"{name} | {success[name].mean():.3f} | {shuffled.mean():.3f} | "
              f"{training.mean():.3f} | {mismatch.mean():.3f}")
        steps = np.arange(1, training.shape[1] + 1) * settings["timesteps"] / (training.shape[1] * 1e6)
        learning.plot(steps, training.mean(axis=0), label=label)
    print(f"Realized correct emitted words at final evaluation: {100 * channel_reference[:, -1].mean():.3f}%")
    print("Final paired differences (pp), percentile bootstrap interval, seeds positive/tied/negative")
    comparisons = [("consistent", "none"), ("canon_rel", "none"), ("canon", "none"),
                   ("canon_rel", "consistent"), ("canon", "consistent")]
    for row, (treatment, baseline) in enumerate(comparisons):
        difference = success[treatment] - success[baseline]
        interval = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
        signs = [(difference > 0).sum(), (difference == 0).sum(), (difference < 0).sum()]
        print(f"{treatment} - {baseline}: {difference.mean():+.3f} "
              f"[{interval[0]:+.3f}, {interval[1]:+.3f}] {signs[0]}/{signs[1]}/{signs[2]}")
        print("  per seed:", ", ".join(f"{x:+.2f}" for x in difference))
        paired.scatter(difference, row + np.linspace(-.13, .13, seeds), s=13, color="#678ca7")
        paired.plot(interval, [row, row], color="#8d3727", lw=2)
        paired.scatter(difference.mean(), row, marker="D", s=28, color="#8d3727")
    learning.set(xlabel="Training steps (millions)", ylabel="Evaluation success (%)",
                 title="Success on the original goal", ylim=(0, 100))
    learning.legend(frameon=False, fontsize=8)
    paired.axvline(0, color="#999999", lw=1, zorder=0)
    short = {"none": "No HER", "consistent": "TCHR", "canon_rel": "Rel. only", "canon": "All"}
    paired.set_yticks(range(len(comparisons)), [f"{short[t]} − {short[b]}" for t, b in comparisons])
    paired.invert_yaxis()
    paired.set(xlabel="Final success difference (pp)", title="Paired seeds and mean (95% interval)")
    for axis in (learning, paired):
        axis.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"Fixed speaker q={settings['fixed_speaker']} · HER ratio {settings['ratio']} · {seeds} seeds")
    fig.savefig(args.figure, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
