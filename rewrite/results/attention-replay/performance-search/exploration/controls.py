"""Compare three listener replay rules under identical scripted exploration."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import guided_trainer as trainer

root = Path(trainer.a.output_dir)
root.mkdir(parents=True, exist_ok=True)
reference = root.parent / 'results'
rate = json.loads((reference / 'summary.json').read_text())['selected']
assert jax.default_backend() == 'gpu' and trainer.K == 3 and trainer.a.timesteps == 10_000_000

def run_arm(rule):
    phase = trainer.make_phase(trainer.CODE[rule], trainer.NU)
    def single(seed):
        key = jax.random.PRNGKey(seed)
        _, result = phase(jax.random.fold_in(key, 1), jax.random.fold_in(key, 2),
                          jnp.array([0., 0., 0., rate], dtype=jnp.float32))
        return result['final'], result['goal'], result['initial']
    batch = jax.jit(jax.vmap(single))
    success = []
    for start in range(2026121100, 2026121132, 8):
        file = root / f'{start}_{rule}.npz'
        seeds = np.arange(start, start + 8, dtype=np.uint32)
        if not file.exists():
            print('training', file.name, flush=True)
            final, goal, initial = jax.device_get(batch(seeds))
            assert np.isfinite(final).all()
            with file.with_suffix('.part').open('wb') as handle:
                np.savez_compressed(handle, seed=seeds, final=final, goal=goal, initial=initial)
            file.with_suffix('.part').replace(file)
        with np.load(file) as arm, np.load(reference / f'{start}_guide{rate:g}.npz') as other:
            for key in ('seed', 'goal', 'initial'):
                np.testing.assert_array_equal(arm[key], other[key])
            success.extend(arm['final'][:, 1])
    return float(np.mean(success))

summary = {rule: run_arm(rule) for rule in ('canon', 'none', 'naive')}
(root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(summary, flush=True)
