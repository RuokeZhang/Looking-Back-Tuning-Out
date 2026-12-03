"""Summarize the three matched dialogue or arithmetic-hint arms."""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["dialogue", "hints"])
parser.add_argument("directory", type=Path)
args = parser.parse_args()

if args.task == "dialogue":
    outcomes = {}
    reference = None
    for arm in ["tchr_full", "canon_rel", "canon"]:
        run = json.loads((args.directory / f"dialogue-{arm}.json").read_text())
        config = {k: v for k, v in run["args"].items() if k not in {"methods", "out"}}
        assert config["seed"] == 0 and config["seeds"] == 32 and config["timesteps"] == 1e7
        assert reference is None or reference == config
        reference = config
        data = run["methods"][arm]
        final = np.asarray(data["final"])
        assert len(final) == 32 and np.isfinite(final).all()
        success = final[:, data["final_cols"].index("success")]
        shuffled = final[:, data["final_cols"].index("success_shuffled")]
        outcomes[arm] = np.stack([success, success-shuffled], axis=1)
        print(f"{arm}: final success {success.mean():.4f}, shuffle drop {(success-shuffled).mean():.4f}")
    rng = np.random.default_rng(20261203)
    indices = rng.integers(32, size=(20000, 32))
    for arm, baseline in [("canon", "tchr_full"), ("canon_rel", "tchr_full"), ("canon", "canon_rel")]:
        delta = outcomes[arm] - outcomes[baseline]
        intervals = np.quantile(delta[indices].mean(axis=1), [.025, .975], axis=0)
        for column, metric in enumerate(("success", "shuffle drop")):
            print(f"{arm} minus {baseline}, {metric}: {delta[:, column].mean():+.4f} "
                  f"[{intervals[0, column]:+.4f}, {intervals[1, column]:+.4f}]")
else:
    reference = None
    for arm in ["tchr", "canon_rel", "canon"]:
        run = json.loads((args.directory / f"natural-q075-{arm}-s0.json").read_text())
        config = {k: v for k, v in run["args"].items() if k not in {"rule", "out"}}
        assert config["seed"] == 0 and config["q"] == .75 and run["args"]["rule"] == arm
        assert reference is None or reference == config
        reference = config
        assert config["iters"] == 100 and config["eval_every"] == 25 and config["eval_n"] == 128
        assert [point["iter"] for point in run["log"]] == [0, 25, 50, 75, 100]
        assert run["log"][-1] == run["final"]
        for checkpoint in run["log"]:
            for key in ["acc_true", "acc_shuf", "cf_follow", "cf_stay"]:
                assert 0 <= checkpoint[key] <= 1
            assert np.isclose(checkpoint["hint_use"], checkpoint["acc_true"] - checkpoint["acc_shuf"])
            print(f"{arm} iteration {checkpoint['iter']}: accuracy {checkpoint['acc_true']:.3f}, "
                  f"hint use {checkpoint['hint_use']:.3f}, counterfactual follow {checkpoint['cf_follow']:.3f}")
