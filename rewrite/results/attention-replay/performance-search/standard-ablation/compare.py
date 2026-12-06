"""Compare standard and canonical replay on matched seeds and evaluation layouts."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
arms = {'plain': 'sem0_vec0_shuffle0', 'supervised': 'sem0.1_vec0.1_shuffle0'}
success = {}
for arm, suffix in arms.items():
    canonical = []
    standard = []
    for seed in range(2026120700, 2026120732, 8):
        name = f'{seed}_{suffix}.npz'
        with np.load(root.parent / 'results' / name) as first, np.load(root / 'results' / name) as second:
            for key in ('seed', 'goal', 'initial'):
                np.testing.assert_array_equal(first[key], second[key])
            canonical.extend(first['final'][:, 1])
            standard.extend(second['final'][:, 1])
    success[arm] = np.array(canonical) - np.array(standard)

indices = np.random.default_rng(8335).integers(0, 32, (100000, 32))
def estimate(values):
    return {'difference': float(values.mean()), 'ci95': np.quantile(values[indices].mean(1), [.025, .975]).tolist()}

results = {name: estimate(values) for name, values in success.items()}
results['interaction'] = estimate(success['supervised'] - success['plain'])
print(json.dumps(results, indent=2))
