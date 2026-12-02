"""Compare success filters with balanced HER, pairing the original replication seeds."""
from statistics import mean
from report import TASKS, interval, read, terminal_scores

baseline = terminal_scores(64, confirm=True)
rows = [r for r in read("success.jsonl") if r["step"] == 1024]
methods = ("hit_only", "successful_episodes")
by_task = {task: {} for task in TASKS}
for row in rows:
    task, seed = row["task"], row["seed"]
    assert seed not in by_task[task] and row["batch"] == 64
    by_task[task][seed] = dict(row["means"], balanced=baseline[task][seed]["stratified"])
for task in TASKS:
    assert set(by_task[task]) == set(baseline[task])
    kept = [r["retained_rows"] for r in rows if r["task"] == task]
    print(task, "retained %", {m:round(100*mean(r[m] for r in kept)/32768,2) for m in methods})
by_task["average"] = {s:{m:mean(by_task[t][s][m] for t in TASKS) for m in (*methods,"balanced")}
                      for s in baseline["average"]}
for task, scores in by_task.items():
    print(task, "means", {m:round(mean(r[m] for r in scores.values()),3) for m in (*methods,"balanced")})
    for m in methods:
        print("  balanced minus",m,tuple(round(x,3) for x in interval([r["balanced"]-r[m] for r in scores.values()])))
