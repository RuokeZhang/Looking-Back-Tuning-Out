"""Test original-goal supervision under standard hindsight replay."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import aux_base as trainer

root = Path(trainer.a.output_dir)
root.mkdir(parents=True, exist_ok=True)
assert jax.default_backend() == 'gpu' and trainer.K == 3 and trainer.a.timesteps == 10_000_000
phase = trainer.make_phase(trainer.CODE['naive'], trainer.NU)


def single(seed, weights):
    key = jax.random.PRNGKey(seed)
    _, result = phase(jax.random.fold_in(key, 1), jax.random.fold_in(key, 2), weights)
    return result['final'], result['curve'], result['mi'], result['goal'], result['initial']


run = jax.jit(jax.vmap(single, in_axes=(0, None)))


def evaluate(first, count, semantic, spatial, shuffled=False):
    batches = []
    for start in range(first, first + count, 8):
        file = root / f'{start}_sem{semantic:g}_vec{spatial:g}_shuffle{int(shuffled)}.npz'
        if not file.exists():
            print('training', file.name, flush=True)
            seeds = np.arange(start, start + 8, dtype=np.uint32)
            result = jax.device_get(run(seeds, jnp.array([semantic, spatial, float(shuffled)], dtype=jnp.float32)))
            assert all(np.isfinite(x).all() for x in result)
            with file.with_suffix('.part').open('wb') as handle:
                np.savez_compressed(handle, seed=seeds, final=result[0], curve=result[1], mi=result[2], goal=result[3], initial=result[4])
            file.with_suffix('.part').replace(file)
        with np.load(file) as study:
            baseline = root / f'{start}_sem0_vec0_shuffle0.npz'
            if file != baseline:
                with np.load(baseline) as paired:
                    for key in ('seed', 'initial', 'goal'):
                        np.testing.assert_array_equal(paired[key], study[key])
            batches.extend(study['final'][:, 1].tolist())
    print('success', first, semantic, spatial, shuffled, np.mean(batches), flush=True)
    return np.array(batches)


holdout = 2026120700
baseline = evaluate(holdout, 32, 0, 0)
candidate = evaluate(holdout, 32, .1, .1)
placebo = evaluate(holdout, 32, .1, .1, True)
indices = np.random.default_rng(4381).integers(0,32,(100000,32))
def contrast(left,right):
    delta = left-right
    return dict(mean=float(delta.mean()),ci95=np.quantile(delta[indices].mean(1),[.025,.975]).tolist())
summary = dict(baseline=baseline.mean(),candidate=candidate.mean(),placebo=placebo.mean(),versus_baseline=contrast(candidate,baseline),versus_placebo=contrast(candidate,placebo))
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
(root/'DONE').write_text('complete\n')
