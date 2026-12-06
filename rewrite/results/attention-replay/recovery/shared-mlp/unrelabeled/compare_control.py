"""Compare final success under the two warm starts on paired maps and seed IDs."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
samples = {name: [] for name in ('standard_prefix', 'unrelabeled_prefix', 'standard_then_chr', 'unrelabeled_then_chr', 'fresh_chr')}
ids = []
for chunk in sorted(p for p in (here / 'production').iterdir() if p.is_dir()):
    previous = here.parent / 'production' / chunk.name
    paths = (previous/'prefix.npz', chunk/'prefix.npz', previous/'keep.npz', chunk/'keep.npz', previous/'fresh.npz')
    with np.load(paths[0]) as reference:
        ids.extend(reference['seed'].tolist())
        for name, path in zip(samples, paths):
            with np.load(path) as data:
                for field in ('seed', 'initial', 'goal', 'alternate'):
                    np.testing.assert_array_equal(data[field], reference[field])
                samples[name].extend(data['final'][:, 1].tolist())
assert sorted(ids) == list(range(2026120500, 2026120532))
rng = np.random.default_rng(30691)
indices = rng.integers(0, len(ids), size=(100000, len(ids)))
contrasts = {}
for first, second in [('unrelabeled_then_chr','standard_then_chr'), ('fresh_chr','unrelabeled_then_chr'), ('fresh_chr','standard_then_chr')]:
    diff = np.subtract(samples[first], samples[second])
    contrasts[first + '_minus_' + second] = {'mean':float(diff.mean()), 'ci95':np.quantile(diff[indices].mean(1), [.025,.975]).tolist()}
print(json.dumps({'seeds': ids, 'success': samples, 'means':{k:np.mean(v) for k,v in samples.items()}, 'contrasts':contrasts},indent=2))
