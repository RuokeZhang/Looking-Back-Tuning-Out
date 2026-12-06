"""Summarize the continuous screen and the three independent fixed-channel batches."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RULES = ("none", "consistent", "canon_rel", "canon")
LABELS = ("No HER", "Sampled TCHR", "Canonical, relabeled only", "Canonical, all")


def load_batch(directory, prefix, nseeds, root_seed):
    metrics = {}
    reference_keys = None
    channel = None
    for rule in RULES:
        raw = json.loads((directory / f"{prefix}-{rule}.json").read_text())
        cfg = raw["args"]
        assert cfg["methods"] == rule and cfg["seeds"] == nseeds and cfg["seed"] == root_seed
        assert cfg["ratio"] == 0.8 and cfg["timesteps"] == 10_000_000 and cfg["reward"] == "sparse"
        keys = [tuple(key) for key in raw["seed_keys"]]
        assert len(set(keys)) == nseeds
        if reference_keys is not None:
            assert keys == reference_keys
        reference_keys = keys
        data = raw["methods"][rule]
        cols = data["cols"]
        curve = np.asarray(data["curve"])[:, :, cols.index("success")]
        final = np.asarray(data["final"])
        assert curve.shape == (nseeds, 20) and final.shape == (nseeds, len(cols))
        assert np.isfinite(final).all() and np.isfinite(data["curve"]).all()
        if prefix.startswith("q2"):
            assert cfg["fixed_speaker"] == 0.75
            observed = final[:, cols.index("emitted_message_matches_original_goal")]
            if channel is not None:
                np.testing.assert_array_equal(channel, observed)
            channel = observed
        else:
            assert cfg["grad_steps"] == 8 and cfg["hidden"] == 128 and not cfg["oracle_msg"]
        shuffled = "success_shuf" if "success_shuf" in cols else "success_shuffled"
        success = final[:, cols.index("success")]
        metrics[rule] = (100 * curve, 100 * success, 100 * (success - final[:, cols.index(shuffled)]))
    return reference_keys, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    _, continuous = load_batch(folder, "q1-continuous", 8, 0)
    pilot_path = Path(__file__).with_name("fixed-q075-10m.json")
    used_keys = set(map(tuple, json.loads(pilot_path.read_text())["seed_keys"]))
    discrete = []
    for seed in (401, 402, 403):
        keys, metrics = load_batch(folder, f"q2-{seed}", 32, seed)
        assert used_keys.isdisjoint(keys)
        used_keys.update(keys)
        discrete.append(metrics)
    rng = np.random.default_rng(20261202)
    cont_draws = rng.integers(8, size=(50_000, 8))
    disc_draws = [rng.integers(32, size=(50_000, 32)) for _ in discrete]
    print("Continuous: mean training success, final success, final message use (all in % or pp)")
    fig, (curves, effects) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    steps = 0.0005 + np.arange(20) * 0.5
    for rule, label in zip(RULES, LABELS):
        curve, final, use = continuous[rule]
        curves.plot(steps, curve.mean(axis=0), label=label)
        print(f"{rule}: {curve.mean():.2f}, {final.mean():.2f}, {use.mean():.2f}")
    for treatment in ("canon_rel", "canon"):
        delta = (continuous[treatment][0] - continuous["consistent"][0]).mean(axis=1)
        interval = np.quantile(delta[cont_draws].mean(axis=1), [.025, .975])
        print(f"{treatment} minus TCHR, mean training success {delta.mean():+.2f} "
              f"[{interval[0]:+.2f}, {interval[1]:+.2f}]; paired seeds {np.round(delta,2)}")
    curves.set(title="Continuous messages · 8 paired seeds", xlabel="Training steps (millions)",
               ylabel="Evaluation success (%)", ylim=(0, 102))
    curves.legend(frameon=False, fontsize=8)
    print("Discrete: final success in each new batch, then pooled final success / mean training success")
    for rule in RULES:
        means = [batch[rule][1].mean() for batch in discrete]
        auc = np.mean([batch[rule][0].mean() for batch in discrete])
        print(f"{rule}: {np.round(means,2)}; pooled {np.mean(means):.2f} / {auc:.2f}")
    comparisons = [("consistent", "none"), ("canon_rel", "consistent"), ("canon", "consistent"),
                   ("canon_rel", "none"), ("canon", "none")]
    for row, (left, right) in enumerate(comparisons):
        gaps = [batch[left][1] - batch[right][1] for batch in discrete]
        batch_means = [gap.mean() for gap in gaps]
        bootstrap = np.mean([gap[draw].mean(axis=1) for gap, draw in zip(gaps, disc_draws)], axis=0)
        interval = np.quantile(bootstrap, [.025, .975])
        mean = np.mean(batch_means)
        print(f"{left} minus {right}: {np.round(batch_means,2)}; pooled {mean:+.2f} "
              f"[{interval[0]:+.2f}, {interval[1]:+.2f}]")
        effects.scatter(batch_means, row + np.array([-.10, 0, .10]), color="#6989a0", s=20)
        effects.plot(interval, [row, row], color="#8d3727", linewidth=2)
        effects.scatter(mean, row, marker="D", color="#8d3727", s=30)
    labels = ["TCHR − no HER", "Rel. only − TCHR", "All − TCHR", "Rel. only − no HER", "All − no HER"]
    effects.set_yticks(range(len(labels)), labels)
    effects.invert_yaxis()
    effects.axvline(0, color="#888888", zorder=0, linewidth=1)
    effects.set(title="Fixed noisy speaker · 3 × 32 new seeds",
                xlabel="Final success difference (percentage points)")
    for axis in (curves, effects):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "q12-results.png", dpi=170)
    plt.close(fig)
    with (folder / "per-seed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["experiment", "root_seed", "seed_index", "rule", "mean_training_success_pct",
                         "final_success_pct", "final_message_use_pp"])
        for experiment, root_seed, batch in [("continuous", 0, continuous), *[
                ("fixed", root, batch) for root, batch in zip((401,402,403), discrete)]]:
            for rule, (curve, final, use) in batch.items():
                for index, (average, success, gap) in enumerate(zip(curve.mean(axis=1), final, use)):
                    writer.writerow([experiment, root_seed, index, rule, average, success, gap])


if __name__ == "__main__":
    main()
