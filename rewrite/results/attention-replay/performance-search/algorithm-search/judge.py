"""Train and evaluate a fixed eight-landmark CHR proposal on paired seeds."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import her_slk as trainer
from rules import compile_rule

request = json.load(sys.stdin)
root = Path(trainer.a.output_dir)
root.mkdir(parents=True, exist_ok=True)
assert trainer.K == 8 and trainer.a.timesteps == 10_000_000 and jax.default_backend() == 'gpu'
for name in ('loss','replay'):
    setattr(trainer, name + '_rule', compile_rule(name, request['settings'][name]))
phase = trainer.make_phase(trainer.CODE['canon'], trainer.NU)

def single(seed, weights):
    key = jax.random.PRNGKey(seed)
    _, result = phase(jax.random.fold_in(key, 1), jax.random.fold_in(key, 2), weights)
    return result['final'], result['initial'], result['goal']

batch = jax.jit(jax.vmap(single, in_axes=(0, None)))
settings = request['settings']
weights = jnp.array([.1,.1,0.,.3,0.,0.,0.], dtype=jnp.float32)
signature = json.dumps(settings, sort_keys=True)
scores = []
shuffled = []
for start in request['starts']:
    path = root / f'{start}.npz'
    if not path.exists():
        seeds = np.arange(start, start + 8, dtype=np.uint32)
        final, initial, goal = jax.device_get(batch(seeds, weights))
        assert np.isfinite(final).all()
        with path.with_suffix('.part').open('wb') as handle:
            np.savez_compressed(handle, seed=seeds, final=final, initial=initial, goal=goal, signature=signature)
        path.with_suffix('.part').replace(path)
    with np.load(path) as record:
        assert record['signature'].item() == signature
        scores.extend(record['final'][:, 1].tolist())
        shuffled.extend(record['final'][:, 3].tolist())
print('SCORES ' + json.dumps({'success':scores,'shuffled':shuffled}), flush=True)
