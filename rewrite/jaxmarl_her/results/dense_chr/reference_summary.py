"""Summarize dense Reference runs from the author's rewrite/jaxmarl_her/results."""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


def read_batch(path, root_seed, on_target):
    run = json.loads(path.read_text())
    expected = dict(seed=root_seed, seeds=32, reward="dense", timesteps=1e7, ratio=0.8,
                    radius=0.1, layers=4, hidden=64, ps=0.1, mixer="vdn",
                    ontarget=on_target, oracle_msg=False, own_reward=False)
    for key, value in expected.items():
        if run["args"][key] != value:
            raise ValueError(f"{path}: unexpected {key}={run['args'][key]}")
    returns = {}
    for method, data in run["methods"].items():
        if len(data["final"]) != expected["seeds"]:
            raise ValueError(f"{path}: incomplete {method} batch")
        column = data["cols"].index("return")
        returns[method] = [row[column] for row in data["final"]]
    return returns


def summarize(label, batches):
    print(label)
    print("Root | Seeds | No HER | TCHR | CHR | CHR minus TCHR")
    pooled_differences = []
    for root_seed, batch in enumerate(batches):
        differences = [a - b for a, b in zip(batch["canon"], batch["consistent"], strict=True)]
        pooled_differences.extend(differences)
        print(f"{root_seed} | {len(differences)} | {mean(batch['none']):.2f} | "
              f"{mean(batch['consistent']):.2f} | {mean(batch['canon']):.2f} | {mean(differences):+.2f}")
    difference = mean(pooled_differences)
    margin = 1.96 * stdev(pooled_differences) / sqrt(len(pooled_differences))
    print(f"Mean within-seed difference {difference:+.2f}, approximate 95% normal interval "
          f"[{difference - margin:+.2f}, {difference + margin:+.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--standard-chr", type=Path)
    args = parser.parse_args()
    archive = args.results / "canon_rep" / "ref_dense_mistake"
    first_batch = read_batch(archive / "ref_check_s0.json", 0, True)
    first_batch["canon"] = read_batch(archive / "ref_canon_s0.json", 0, True)["canon"]
    summarize("Dense reward with on-target relabeling", [first_batch] + [
        read_batch(archive / f"ref_s{seed}.json", seed, True) for seed in (1, 2)])
    if args.standard_chr:
        standard = read_batch(args.results / "S_ref_dense_r0.8.json", 0, False)
        standard["canon"] = read_batch(args.standard_chr, 0, False)["canon"]
        summarize("Dense reward with nearest-future relabeling (main table)", [standard])
