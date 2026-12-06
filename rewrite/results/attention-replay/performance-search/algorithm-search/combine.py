"""Post-search paired evaluation. Round 31 is the prespecified 22 + 29 combination."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rules import compile_rule

state = Path("state")
starts = list(range(2026122200, 2026122232, 8))

def read(name):
    return json.loads((state / f"{name}.json").read_text())

def save(name, data):
    path = state / f"{name}.json"
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)

def train(directory, name, settings):
    request = dict(settings=settings, starts=starts)
    command = [sys.executable, "-u", "judge.py", "--k", "8", "--output-dir", f"results/{directory}"]
    result = subprocess.run(command, input=json.dumps(request), text=True, stdout=subprocess.PIPE, check=True)
    scores = json.loads(result.stdout.split("SCORES ")[-1])
    record = dict(**request, **scores, mean=float(np.mean(scores["success"])))
    save(name, record)
    print(name, record["mean"], flush=True)
    return record

original = read("proposal_29")
opening = "\n".join(read("proposal_22")["loss"].splitlines()[2:4])
assert "opening_target = mean(all_target, axis=1)" in opening and "td_target = stop(where(active > 0, target, opening_target))" in opening
assert original["loss"].count("q - stop(target)") == 1
combined = dict(original, hypothesis="Round 29 with round 22 pre-message TD averaging only.",
                loss=opening + "\n" + original["loss"].replace("q - stop(target)", "q - td_target"))
compile_rule("loss", combined["loss"])
save("proposal_31", combined)
combo = train("round_31", "round_31", combined)
while not (state / "frozen_30.json").exists():
    time.sleep(5)
directory = "round_29"
if read("frozen_30")["loss"] == original["loss"]:
    directory = "confirmation_candidate"
    while not (state / "confirmation_candidate_30.json").exists():
        time.sleep(5)
    baseline = read("confirmation_candidate_30")
else:
    baseline = train(directory, "confirmation_round_29", original)
assert baseline["settings"] == original
for folder, record in [(directory, baseline), ("round_31", combo)]:
    assert record["starts"] == starts
    for index, start in enumerate(starts):
        with np.load(f"results/{folder}/{start}.npz") as data, np.load(f"results/round_31/{start}.npz") as paired:
            for key in ("initial", "goal", "seed"):
                np.testing.assert_array_equal(data[key], paired[key])
            np.testing.assert_array_equal(data["seed"], np.arange(start, start + 8))
            assert json.loads(data["signature"].item()) == record["settings"]
            np.testing.assert_array_equal(data["final"][:, 1], record["success"][8*index:8*index+8])
delta = np.array(combo["success"]) - baseline["success"]
draws = np.random.default_rng(7611).choice(delta, (100000, 32)).mean(axis=1)
summary = dict(round_29=baseline["mean"], combined=combo["mean"], difference=float(delta.mean()),
               wins=int((delta > 0).sum()), ci95=np.quantile(draws, [.025, .975]).tolist())
save("combined_22_29", summary)
print(summary, flush=True)

