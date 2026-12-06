"""Validate the paired maps and report final success with seed-level uncertainty."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent / 'production'
seeds, results = [], {arm: [] for arm in ('prefix', 'keep', 'fresh')}
for chunk in sorted(p for p in root.iterdir() if p.is_dir()):
    with np.load(chunk / 'prefix.npz') as reference:
        seeds.extend(reference['seed'].tolist())
        for arm, values in results.items():
            with np.load(chunk / f'{arm}.npz') as sample:
                for field in ('seed', 'initial', 'goal', 'alternate'):
                    np.testing.assert_array_equal(reference[field], sample[field])
                values.extend(sample['final'][:, 1].tolist())
assert sorted(seeds) == list(range(2026120500, 2026120532))
difference = np.asarray(results['fresh']) - results['keep']
bootstrap = np.random.default_rng(30691).choice(difference, (100000, len(seeds))).mean(axis=1)
print(json.dumps(dict(seeds=seeds, success=results, mean={k:np.mean(v) for k,v in results.items()},
                      fresh_minus_keep=difference.mean(), paired_ci95=np.quantile(bootstrap, [.025,.975]).tolist(),
                      fresh_higher=int((difference>0).sum())), indent=2))
