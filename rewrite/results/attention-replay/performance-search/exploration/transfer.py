"""Transfer the three-goal exploration probability to eight goals without retuning."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import guided_trainer as trainer

root = Path(trainer.a.output_dir)
root.mkdir(parents=True, exist_ok=True)
assert jax.default_backend() == 'gpu' and trainer.K == 8 and trainer.a.timesteps == 10_000_000
phase = trainer.make_phase(trainer.CODE['canon'], trainer.NU)


def single(seed, weights):
    key = jax.random.PRNGKey(seed)
    _, result = phase(jax.random.fold_in(key, 1), jax.random.fold_in(key, 2), weights)
    return result['final'], result['curve'], result['mi'], result['goal'], result['initial']


run = jax.jit(jax.vmap(single, in_axes=(0, None)))


def evaluate(first, count, rate):
    batches = []
    for start in range(first, first + count, 8):
        file = root / f'{start}_guide{rate:g}.npz'
        if not file.exists():
            print('training', file.name, flush=True)
            seeds = np.arange(start, start + 8, dtype=np.uint32)
            result = jax.device_get(run(seeds, jnp.array([.1, .1, 0., rate], dtype=jnp.float32)))
            assert all(np.isfinite(x).all() for x in result)
            with file.with_suffix('.part').open('wb') as handle:
                np.savez_compressed(handle, seed=seeds, final=result[0], curve=result[1], mi=result[2], goal=result[3], initial=result[4])
            file.with_suffix('.part').replace(file)
        with np.load(file) as study:
            baseline = root / f'{start}_guide0.npz'
            if file != baseline:
                with np.load(baseline) as paired:
                    for key in ('seed', 'initial', 'goal'):
                        np.testing.assert_array_equal(paired[key], study[key])
            batches.extend(study['final'][:, 1].tolist())
    print('success', first, rate, np.mean(batches), flush=True)
    return np.array(batches)


holdout = 2026121400
selected = json.loads((root.parent / 'results' / 'summary.json').read_text())['selected']
baseline = evaluate(holdout, 32, 0.)
candidate = evaluate(holdout, 32, selected)
difference = candidate - baseline
bootstrap = np.random.default_rng(5530).choice(difference, (100000, 32)).mean(axis=1)
summary = dict(selected=selected, baseline=baseline.mean(), candidate=candidate.mean(),
               difference=difference.mean(), ci95=np.quantile(bootstrap,[.025,.975]).tolist(), wins=int((difference>0).sum()))
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
(root/'DONE').write_text('complete\n')
