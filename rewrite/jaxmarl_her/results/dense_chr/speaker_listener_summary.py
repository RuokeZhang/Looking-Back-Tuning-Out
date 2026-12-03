"""Compare completed dense speaker–listener runs with their published main-table baselines."""

import argparse
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev


def final_returns(run, method):
    data = run["methods"][method]
    column = data["cols"].index("return")
    returns = [row[column] for row in data["final"]]
    if len(returns) != 32 or not all(map(isfinite, returns)):
        raise ValueError(f"Incomplete final returns for {method}")
    return returns


def summarize(task, baseline_path, result_path):
    baseline = json.loads(baseline_path.read_text())
    result = json.loads(result_path.read_text())
    excluded = {"out", "methods"}
    if ({k: v for k, v in baseline["args"].items() if k not in excluded}
            != {k: v for k, v in result["args"].items() if k not in excluded}):
        raise ValueError(f"Training configuration differs from the {task} baseline")
    methods = [final_returns(baseline, name) for name in ("none", "naive", "consistent")]
    chr_returns = final_returns(result, "canon")
    gains = [a - b for a, b in zip(chr_returns, methods[-1], strict=True)]
    gain = mean(gains)
    margin = 1.96 * stdev(gains) / sqrt(len(gains))
    cells = [f"{mean(values):.2f} ± {stdev(values) / sqrt(len(values)):.2f}"
             for values in [*methods, chr_returns]]
    return " | ".join([task, *cells, f"{gain:+.2f} [{gain-margin:+.2f}, {gain+margin:+.2f}]"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_directory", type=Path)
    args = parser.parse_args()
    outputs = Path(__file__).resolve().parent
    rows = [
        summarize("Discrete", args.baseline_directory / "S_sl_dense_r0.8.json", outputs / "discrete-canon.json"),
        summarize("Continuous", args.baseline_directory / "S_cont_dense.json", outputs / "continuous-canon.json"),
    ]
    print("Dense speaker–listener, 32 seeds. Final return (mean ± SE); higher is better.\n")
    print("Task | No HER | Standard HER | TCHR | CHR | Paired CHR − TCHR [approx. 95% CI]")
    print("--- | ---: | ---: | ---: | ---: | ---:")
    print("\n".join(rows))
