"""Print the paired terminal contrasts from the stored GPU runs."""
import json
from pathlib import Path

path = Path(__file__).with_name("escape.jsonl")
methods = ["ordinary", "coherent_once", "imbalance_min", "iid_once", "small_random"]
print("spacing start_sd angle_rad", *methods)
for line in path.read_text().splitlines():
    run = json.loads(line)
    gains = run["gains"]["128"]
    print(run["spacing"], run["start_sd"], round(run["angle"], 3),
          *(round(gains[name], 4) for name in methods))
