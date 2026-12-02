"""Summarize paired gains across training seeds and gradient audits across checkpoints."""
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parent
TASKS = ("gate", "arm", "car")

def read(name):
    return [json.loads(s) for s in (BASE/name).read_text().splitlines()]

def terminal_scores(batch, confirm=False):
    filename = "confirmation.jsonl" if confirm else ("stratified.jsonl" if batch == 64 else "stratified32.jsonl")
    rows = read(filename)
    if confirm:
        orig = {(r["task"], r["seed"], r["step"]):r["means"]["ordinary"] for r in read("ordinary.jsonl")}
        for r in rows:
            r["means"]["ordinary"] = orig[r["task"],r["seed"],r["step"]]
    by_task = defaultdict(dict)
    for row in rows:
        if row["step"] == 1024:
            by_task[row["task"]][row["seed"]] = row["means"]
    seeds = set.intersection(*(set(by_task[t]) for t in TASKS))
    expected = 32 if confirm else 12
    if len(seeds) != expected or len(rows) != 6 * expected:
        raise ValueError("Incomplete training log")
    by_task["average"] = {s: {m: mean(by_task[t][s][m] for t in TASKS)
                              for m in by_task[TASKS[0]][s]} for s in seeds}
    return by_task

def interval(values):
    # Marginal 95% Student interval across paired training seeds.
    center = mean(values)
    critical = {12: 2.201, 32: 2.0395}[len(values)]
    half = critical * stdev(values) / sqrt(len(values))
    return center, center-half, center+half

def comparison(runs, ref):
    return interval([m["stratified"]-m[ref] for m in runs.values()])

if __name__ == "__main__":
    for batch in (64, 32):
        for task, runs in terminal_scores(batch).items():
            print(batch, task, {ref:tuple(round(v,3) for v in comparison(runs,ref))
                                for ref in ("iid","unsorted")})
    for task, runs in terminal_scores(64, confirm=True).items():
        print("replication", task, {ref:tuple(round(v,3) for v in comparison(runs,ref))
                                    for ref in ("iid","unsorted","ordinary")})
    audit = read("audit.jsonl")
    assert len(audit)==18
    for task in TASKS:
        a = [x for x in audit if x["task"]==task]
        print(task, "fraction of additive variance removed", mean(x["variance_fraction_removed"]["stratified"] for x in a),
              "effective iid B for 32", mean(x["equivalent_iid_batch"]["32"] for x in a),
              "fraction of Adam MSE removed at B64", mean(1-x["adam_mse"]["64"][1]/x["adam_mse"]["64"][0] for x in a))
