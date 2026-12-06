"""Evaluate round 5's two ranking terms on paired, fresh seeds after round 30."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import her_slk as trainer
from rules import compile_rule

state = Path('state')
assert (state / 'summary_30.json').is_file()
assert trainer.K in (3, 8) and trainer.a.timesteps == 10_000_000 and jax.default_backend() == 'gpu'
proposal = json.loads((state / 'proposal_05.json').read_text())
body, expression = proposal['loss'].rsplit('return ', 1)
assert expression.strip() == 'values + 0.1 * signaling + 0.1 * listener + 0.25 * move_loss + 0.1 * word_loss'
body = body.replace('arange(8)', f'arange({trainer.K})')
trainer.replay_rule = compile_rule('replay', proposal['replay'])
first = {3: 2026122300, 8: 2026122400}[trainer.K]
prefix = f'ablation_k{trainer.K}_'
arms = {
    'chr': (False, False, False),
    'action': (True, False, False),
    'message': (False, True, False),
    'both': (True, True, False),
    'guided': (False, False, True),
    'guided_both': (True, True, True),
}

def evaluate(name, action, message, guided):
    terms = ['values', '0.1 * signaling']
    if guided:
        terms.append('0.1 * listener')
    if action:
        terms.append('0.25 * move_loss')
    if message:
        terms.append('0.1 * word_loss')
    loss = body + 'return ' + ' + '.join(terms)
    trainer.loss_rule = compile_rule('loss', loss)
    phase = trainer.make_phase(trainer.CODE['canon'], trainer.NU)
    weights = jnp.array([.1, .1, 0., .3 if guided else 0., 0., 0., 0.], dtype=jnp.float32)
    def single(seed):
        key = jax.random.PRNGKey(seed)
        _, data = phase(jax.random.fold_in(key, 1), jax.random.fold_in(key, 2), weights)
        return data['final'], data['initial'], data['goal']
    batch = jax.jit(jax.vmap(single))
    directory = Path('results') / (prefix + name)
    directory.mkdir(exist_ok=True, parents=True)
    scores = []
    for start in range(first, first + 32, 8):
        seeds = np.arange(start, start + 8, dtype=np.uint32)
        path = directory / f'{start}.npz'
        if not path.exists():
            print('Training', prefix + name, start, flush=True)
            final, initial, goal = jax.device_get(batch(seeds))
            assert np.isfinite(final).all()
            with path.with_suffix('.part').open('wb') as handle:
                np.savez_compressed(handle, seed=seeds, final=final, initial=initial, goal=goal,
                                    weights=np.asarray(weights), loss=loss)
            path.with_suffix('.part').replace(path)
        with np.load(path) as data, np.load(Path('results') / (prefix + 'chr') / path.name) as baseline:
            assert data['loss'].item() == loss
            np.testing.assert_array_equal(data['weights'], np.asarray(weights))
            np.testing.assert_array_equal(data['seed'], seeds)
            for field in ('seed', 'initial', 'goal'):
                np.testing.assert_array_equal(data[field], baseline[field])
            scores.extend(data['final'][:, [1, 3]].tolist())
    return np.asarray(scores)

def save(summary):
    target = state / f'ablation_k{trainer.K}.json'
    temporary = target.with_suffix('.part')
    temporary.write_text(json.dumps(summary, indent=2) + '\n')
    temporary.replace(target)

def contrast(delta):
    boot = delta[indices].mean(axis=1)
    return dict(difference=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
                wins=int((delta > 0).sum()))

indices = np.random.default_rng(20261225).integers(0, 32, (100000, 32))
summary = dict(k=trainer.K, first_seed=first, seeds=32, arms={}, contrasts={})
scores = {}
for name, flags in arms.items():
    values = evaluate(name, *flags)
    scores[name] = values[:, 0]
    summary['arms'][name] = dict(success=float(values[:, 0].mean()), shuffled=float(values[:, 1].mean()),
                                 by_seed=values[:, 0].tolist())
    print(name, scores[name].mean(), flush=True)
    save(summary)
for left, right in [('action','chr'), ('message','chr'), ('both','chr'), ('both','action'),
                    ('both','message'), ('guided_both','guided')]:
    summary['contrasts'][f'{left}_minus_{right}'] = contrast(scores[left] - scores[right])
summary['contrasts']['interaction'] = contrast(scores['both'] - scores['action'] - scores['message'] + scores['chr'])
save(summary)
