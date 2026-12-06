"""Analyze CHR speaker codes from paper commit 329819d."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np


def measure_distances(trainer):
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(trainer.resolve()))
    with patch.object(sys, "argv", ["her_slk.py", "--k", "8"]):
        import her_slk
    with patch.object(sys, "argv", ["prop2_geometry.py"]):
        import prop2_geometry

    # The published navigator reads its environment from the geometry module.
    prop2_geometry.env = her_slk.env
    prop2_geometry.K = her_slk.K
    assert prop2_geometry.T == her_slk.T == 25
    keys = jax.random.split(jax.random.PRNGKey(20261202), 4096)
    batch = jax.jit(jax.vmap(prop2_geometry.distances))
    return np.concatenate([np.asarray(batch(chunk)) for chunk in jnp.split(keys, 16)])


def decision_values(channel, discounts):
    # With uniform goal priors, the joint weights sum to one over words and goals.
    joint = channel.T / len(channel)
    map_ties = joint == joint.max(axis=1, keepdims=True)
    uniform_map = map_ties / map_ties.sum(axis=1, keepdims=True)
    scores = discounts[:, None, :] * joint
    map_value = np.sum(scores * uniform_map, axis=(1, 2)).mean()
    nearest_map_value = np.where(map_ties, scores, 0).max(axis=2).sum(axis=1).mean()
    bayes_value = scores.max(axis=2).sum(axis=1).mean()
    assert map_value <= nearest_map_value + 1e-12 and nearest_map_value <= bayes_value + 1e-12
    return dict(map=float(map_value), bayes=float(bayes_value), gain=float(bayes_value-map_value),
                beyond_map_ties=float(bayes_value-nearest_map_value))


def analyze(trainer, distances):
    records = []
    discounts = np.where(distances <= 25, 0.9 ** distances, 0.)
    for root in range(3):
        run = json.loads((trainer / f"results/canon_rep/attn_K8_s{root}.json").read_text())
        args = run["args"]
        assert (args["k"], args["seed"], args["seeds"], args["listener"], args["fixed_speaker"],
                args["gamma"], args["reward"], args["ratio"]) == (8, root, 32, "attn", -1, .9, "sparse", .8)
        method = run["methods"]["canon"]
        baseline_path = "attn/attn_K8.json" if root == 0 else f"rep/attn_K8_s{root}.json"
        baseline = json.loads((trainer / "results" / baseline_path).read_text())
        assert all(baseline["args"][key] == args[key] for key in
                   ("seed", "seeds", "k", "reward", "ratio", "listener", "timesteps", "fixed_speaker"))
        tchr = baseline["methods"]["consistent"]
        assert len(method["cooc"]) == len(method["final"]) == 32
        assert method["cooc_cols"][0] == "(G,M) logged"
        for seed, (windows, final) in enumerate(zip(method["cooc"], method["final"])):
            metrics = dict(zip(method["final_cols"], final, strict=True))
            counts = np.asarray(windows[-1][0])
            assert counts.shape == (8, 8) and np.all((counts == counts.max(1)[:, None]).sum(1) == 1)
            modes = counts.argmax(1)
            noiseless = np.eye(8)[modes]
            record = dict(root=root, seed_index=seed, words=int(metrics["distinct_msgs"]),
                          window_words=len(set(modes)), modes=modes.tolist(), success=metrics["success"],
                          shuffled=metrics["success_shuffled"], shuffle_drop=metrics["success"]-metrics["success_shuffled"])
            record["paired_gain_over_tchr"] = metrics["success"] - tchr["final"][seed][tchr["final_cols"].index("success")]
            for name, channel in [("greedy", noiseless), ("epsilon05", .95*noiseless+.05/8),
                                  ("logged", counts/counts.sum(1, keepdims=True))]:
                record[name] = decision_values(channel, discounts)
            records.append(record)
    return records


def group_summary(records, column):
    groups = [[row for row in records if (row[column] < 8) == shared] for shared in (True, False)]
    summary = {}
    for label, rows in zip(("shared", "distinct"), groups):
        summary[label] = dict(n=len(rows), **{key: np.mean([r[key] for r in rows])
                                              for key in ("success", "shuffled", "shuffle_drop", "paired_gain_over_tchr")})
    # Resample training seeds within root and group, preserving observed group composition.
    rng = np.random.default_rng(20261202)
    for key in ("success", "shuffled", "shuffle_drop"):
        group_means = []
        for rows in groups:
            totals = np.zeros(20000)
            for root in range(3):
                values = [r[key] for r in rows if r["root"] == root]
                totals += rng.choice(values, size=(len(totals), len(values))).sum(axis=1)
            group_means.append(totals / len(rows))
        summary[key + "_difference_ci"] = np.quantile(group_means[0]-group_means[1], [.025, .975]).tolist()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", type=Path, help="paper repository's rewrite/jaxmarl_her directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    distances = measure_distances(args.trainer)
    assert distances.shape == (4096, 8) and np.all((distances >= 1) & (distances <= 26))
    records = analyze(args.trainer, distances)
    summary = {key: group_summary(records, key) for key in ("words", "window_words")}
    summary["unreached_fraction"] = float(np.mean(distances > 25))
    summary["known_goal_value"] = float(np.where(distances <= 25, 0.9 ** distances, 0.).mean())
    summary["by_final_words"] = {}
    for n in sorted({r["words"] for r in records}):
        rows = [r for r in records if r["words"] == n]
        summary["by_final_words"][str(n)] = dict(n=len(rows), success=np.mean([r["success"] for r in rows]))
    for label, rows in [("shared_window", [r for r in records if r["window_words"] < 8]),
                        ("distinct_window", [r for r in records if r["window_words"] == 8])]:
        summary[label] = {name: {metric: np.mean([r[name][metric] for r in rows]) for metric in rows[0][name]}
                          for name in ("greedy", "epsilon05", "logged")}
    args.output.write_text(json.dumps(dict(summary=summary, seeds=records), indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2))
