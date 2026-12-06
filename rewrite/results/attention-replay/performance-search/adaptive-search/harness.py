"""Run ten adaptive Codex proposals locally and dispatch a fixed judge over SSH."""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--ssh-host')
parser.add_argument('--mailbox', action='store_true')
parser.add_argument('--ssh-option', action='append', default=[])
parser.add_argument('--remote-dir', required=True)
parser.add_argument('--runtime', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = args.output.resolve()
root.mkdir(parents=True, exist_ok=True)
if args.ssh_host:
    from bridge import serve
    serve(args, root)
    raise SystemExit(0)
reference = dict(semantic=.1, spatial=.1, guide=.3, alternate=0., task_guidance=0., coverage=0)
schema = {'type':'object', 'properties':{'hypothesis':{'type':'string'}, **{key:{'type':'number'} for key in reference}},
          'required':['hypothesis', *reference], 'additionalProperties':False}
schema_file = root / 'proposal-schema.json'
schema_file.write_text(json.dumps(schema))
deadline = time.monotonic() + 10800

def save(path, data):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)

def judge(name, settings, starts):
    result = root / (name + '.json')
    if result.exists():
        record = json.loads(result.read_text())
        assert record['settings'] == settings and record['starts'] == starts
        return record
    command = ('cd ' + shlex.quote(args.remote_dir) +
               ' && JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/chr-recovery/jax-cache timeout 15m ' +
               shlex.join([args.runtime, '-u', 'judge.py', '--k', '8', '--output-dir', 'results/' + name]))
    for attempt in range(3):
        output = subprocess.run(['bash', '-c', command], input=json.dumps(dict(settings=settings, starts=starts)),
                                text=True, capture_output=True, timeout=min(950, max(1, deadline-time.monotonic())))
        lines = [line[7:] for line in output.stdout.splitlines() if line.startswith('SCORES ')]
        if output.returncode == 0 and len(lines) == 1:
            scores = json.loads(lines[0])
            assert len(scores['success']) == 8*len(starts)
            record = dict(settings=settings, starts=starts, **scores, mean=statistics.mean(scores['success']))
            save(result, record)
            print(name, round(record['mean'], 4), flush=True)
            return record
        if output.returncode != 255 or attempt == 2:
            raise RuntimeError(f'Judge failed ({output.returncode}): {output.stderr[-1200:]} {output.stdout[-400:]}')
        time.sleep(5)

screen = [2026121500]
holdout = list(range(2026121600, 2026121632, 8))
baseline = judge('development_reference', reference, screen)
history = []
for number in range(1, 21):
    proposal_path = root / f'proposal_{number:02}.json'
    previous = [reference] + [row['settings'] for row in history]
    for attempt in range(3):
        if proposal_path.exists():
            proposal = json.loads(proposal_path.read_text())
        else:
            from proposer import prompt_for
            prompt = prompt_for(reference, baseline, history, number, attempt)
            answer = root / f'answer_{number:02}_{attempt}.json'
            command = ['codex','exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check','-s','read-only',
                       '-m','gpt-6.2-astra','-c','model_reasoning_effort="xhigh"','--output-schema',str(schema_file),'-o',str(answer),'-']
            if args.mailbox:
                request = root / 'request.json'
                save(request, dict(number=number, attempt=attempt, baseline=baseline['mean'],
                                   history=[{'settings': row['settings'], 'mean': row['mean'], 'shuffled':row['shuffled']} for row in history]))
                wait_until = min(deadline, time.monotonic() + 600)
                while not answer.exists():
                    if time.monotonic() >= wait_until:
                        raise TimeoutError('Timed out waiting for proposer')
                    time.sleep(2)
            else:
                with (root / f'proposer_{number:02}_{attempt}.log').open('w') as log:
                    subprocess.run(command,input=prompt,text=True,stdout=log,stderr=log,check=True,timeout=min(300,max(1,deadline-time.monotonic())))
            proposal = json.loads(answer.read_text())
        settings = {key:proposal[key] for key in reference}
        if number in (11, 12):
            settings = dict(reference, coverage=number - 10)
            proposal.update(settings)
        allowed_modes = (0,) if number <= 10 else (0, 1, 2)
        if (all(type(x) in (float,int) and 0 <= x <= 1 for k,x in settings.items() if k != 'coverage')
                and settings['coverage'] in allowed_modes and settings not in previous):
            save(proposal_path, proposal)
            break
        if proposal_path.exists():
            raise ValueError('Saved proposal failed validation')
    else:
        raise ValueError('No distinct valid proposal')
    record = judge(f'round_{number:02}',settings,screen)
    history.append(dict(settings=settings, mean=record['mean'], shuffled=statistics.mean(record['shuffled']), hypothesis=proposal['hypothesis']))
best = max(history,key=lambda row:row['mean'])
save(root/'frozen.json',best)
control = judge('confirmation_reference',reference,holdout)
candidate = judge('confirmation_candidate',best['settings'],holdout)
difference = np.array(candidate['success']) - control['success']
draws = np.random.default_rng(6047).choice(difference,(100000,32)).mean(axis=1)
save(root/'summary.json',dict(reference=control['mean'],candidate=candidate['mean'],difference=difference.mean(),
     ci95=np.quantile(draws,[.025,.975]).tolist(),wins=int((difference>0).sum()),selected=best,rounds=20))
