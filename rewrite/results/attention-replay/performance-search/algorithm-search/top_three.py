"""Compare the top three development rules from rounds 1–20 on the first holdout."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

state = Path('state')
starts = list(range(2026122100, 2026122132, 8))

def read(name):
    return json.loads((state / f'{name}.json').read_text())

def save(name, record):
    path = state / f'{name}.json'
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)

def train(name):
    request = dict(settings=read(name)['settings'], starts=starts)
    command = [sys.executable, '-u', 'judge.py', '--k', '8', '--output-dir', f'results/{name}']
    print('Confirming', name, flush=True)
    job = subprocess.run(command, input=json.dumps(request), text=True, stdout=subprocess.PIPE,
                         timeout=1200, check=True)
    scores = json.loads(job.stdout.split('SCORES ')[-1])
    result = dict(**request, **scores, mean=float(np.mean(scores['success'])))
    save('confirmation_' + name, result)
    print(name, result['mean'], flush=True)

def verify(directory, record):
    assert record['starts'] == starts
    scores = []
    for first in starts:
        with np.load(f'results/confirmation_reference/{first}.npz') as ref, np.load(f'results/{directory}/{first}.npz') as data:
            for key in ('seed', 'goal', 'initial'):
                np.testing.assert_array_equal(ref[key], data[key])
            np.testing.assert_array_equal(data['seed'], np.arange(first, first + 8))
            assert json.loads(data['signature'].item()) == record['settings']
            scores.extend(data['final'][:, 1].tolist())
    np.testing.assert_array_equal(scores, record['success'])
    return np.asarray(scores)

ranked = sorted([f'round_{i:02}' for i in range(1, 21)], key=lambda name: read(name)['mean'], reverse=True)[:3]
assert ranked == ['round_10', 'round_18', 'round_05']
for name in ranked[1:]:
    train(name)
while not (state / 'confirmation_candidate.json').exists():
    time.sleep(5)
records = {ranked[0]: read('confirmation_candidate'), **{name: read('confirmation_' + name) for name in ranked[1:]}}
scores = {'reference': verify('confirmation_reference', read('confirmation_reference'))}
for name, record in records.items():
    assert record['settings'] == read(name)['settings']
    scores[name] = verify('confirmation_candidate' if name == ranked[0] else name, record)
indices = np.random.default_rng(7611).integers(0, 32, (100000, 32))
comparisons = {}
for index, name in enumerate(ranked):
    for other in ['reference', *ranked[:index]]:
        delta = scores[name] - scores[other]
        comparisons[f'{name}_minus_{other}'] = dict(difference=float(delta.mean()), wins=int((delta > 0).sum()),
            ci95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist())
summary = dict(development_ranking=ranked, starts=starts, means={k:float(v.mean()) for k,v in scores.items()},
               paired_comparisons=comparisons)
save('top_three', summary)
print(json.dumps(summary), flush=True)
