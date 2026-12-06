"""Analyze the first 32-seed confirmation using the recorded intervention metrics."""
from pathlib import Path
import json

import numpy as np

root = Path(__file__).resolve().parent
arms = {'reference': 'confirmation_reference', 'round_05': 'round_05',
        'round_10': 'confirmation_candidate', 'round_18': 'round_18'}
metrics = {}
for arm, directory in arms.items():
    batches = []
    for start in range(2026122100, 2026122132, 8):
        path = root / 'worker' / 'results' / directory / f'{start}.npz'
        with np.load(path) as batch, np.load(path.parents[1] / 'confirmation_reference' / path.name) as ref:
            np.testing.assert_array_equal(batch['seed'], np.arange(start, start+8))
            for field in ('goal', 'initial'):
                np.testing.assert_array_equal(batch[field], ref[field])
            batches.append(batch['final'])
    final = np.concatenate(batches).astype(float)
    assert final.shape == (32, 9) and np.isfinite(final).all()
    success, shuffled, words, early, late, old = final[:, [1, 3, 4, 5, 7, 8]].T
    metrics[arm] = dict(success=success, shuffled=shuffled, shuffle_gap=success-shuffled,
                        distinct_words=words, new_goal_start=early, new_goal_midpoint=late,
                        old_goal_midpoint=old, midpoint_neither_lower=np.maximum(0, 1-late-old),
                        midpoint_neither_upper=1-np.maximum(late, old), timing_gap=early-late)

full = np.logical_and.reduce([values['distinct_words'] == 8 for values in metrics.values()])
def summarize(mask):
    count = int(mask.sum())
    indices = np.random.default_rng(3814).integers(0, count, size=(100000, count))
    results = {}
    for arm, values in metrics.items():
        results[arm] = {}
        for name, vector in values.items():
            delta = (vector - metrics['reference'][name])[mask]
            results[arm][name] = dict(mean=float(vector[mask].mean()), difference=float(delta.mean()),
                                     wins=int((delta > 0).sum()),
                                     ci95=np.quantile(delta[indices].mean(axis=1), [.025,.975]).tolist())
    return dict(count=count, arms=results)

report = dict(all_seeds=summarize(np.ones(32, dtype=bool)), common_full_vocabulary=summarize(full))
print(json.dumps(report, indent=2))
