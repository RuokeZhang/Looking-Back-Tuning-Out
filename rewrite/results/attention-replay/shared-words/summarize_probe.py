"""Summarize the root-0 shared-word GPU pilot once all four shards finish."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize_condition(row):
    denominator = 2 * row["eligible"]
    if denominator == 0:
        raise ValueError("No eligible layouts for this word")
    assert row["near"] + row["far"] + row["neither"] == denominator
    return dict(near=row["near"]/denominator, far=row["far"]/denominator,
                neither=row["neither"]/denominator, near_minus_far=(row["near"]-row["far"])/denominator,
                both_near=row["near_both"]/row["eligible"],
                heading=(row["heading_sign_sum"]/(2*row["heading_eligible"]) if row["heading_eligible"] else None))


def seed_mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def aggregate(records):
    metrics = []
    for record in records:
        pairs = record["pairs"]
        if not pairs:
            continue
        shared = [summarize_condition(pair["shared"]) for pair in pairs]
        metric = {name: seed_mean([arm[name] for arm in shared]) for name in shared[0]}
        contrasts = [arm["near_minus_far"] - summarize_condition(pair["control"])["near_minus_far"]
                     for pair, arm in zip(pairs, shared) if "control" in pair]
        metric["shared_minus_control"] = seed_mean(contrasts)
        metrics.append(metric)
    print(f"Trained seeds: {len(records)}; with any shared word: "
          f"{sum(len(set(r['words'])) < 8 for r in records)}; with a two-goal word: {len(metrics)}")
    random = np.random.default_rng(20261203)
    for key in metrics[0] if metrics else ():
        values = np.array([r[key] for r in metrics if r[key] is not None])
        if not len(values):
            continue
        line = f"{key:22s} {values.mean():+.4f}  (n={len(values)} seeds)"
        if len(values) >= 2:
            means = random.choice(values, (20000, len(values))).mean(axis=1)
            lower, upper = np.quantile(means, [.025, .975])
            line += f"  descriptive 95% seed bootstrap [{lower:+.4f}, {upper:+.4f}]"
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    records = []
    for shard in range(4):
        path = args.results / f"steps-10000000-shard-{shard}-n8/probe-512.json"
        result = json.loads(path.read_text())
        if (result["backend"], result["trainer_commit"], result["root_seed"], result["layout_seed"],
                result["timesteps"], result["layouts"]) != ("gpu", "329819d", 0, 20261203, 10_000_000, 512):
            raise ValueError(f"Unexpected protocol in {path}")
        records.extend(result["seeds"])
    if sorted(r["seed"] for r in records) != list(range(32)):
        raise ValueError("Expected exactly the original 32 root-0 seed indices")
    aggregate(records)
