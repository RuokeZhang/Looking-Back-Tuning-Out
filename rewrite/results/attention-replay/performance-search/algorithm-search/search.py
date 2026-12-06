"""Compare thirty live, code-level training proposals under a fixed evaluator."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from rules import INPUTS, OPS, REFERENCE, compile_rule

state = Path('state')
state.mkdir(exist_ok=True)
ROUNDS = 30
development = [2026122000]
confirmation = list(range(2026122200, 2026122232, 8))
schema = {'type':'object', 'additionalProperties':False, 'required':list(REFERENCE),
          'properties':{key:{'type':'string'} for key in REFERENCE}}
(state/'schema.json').write_text(json.dumps(schema))

def save(path, data):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)

def evaluate(name, settings, starts):
    suffix = '_30' if name.startswith('confirmation_') else ''
    path = state/f'{name}{suffix}.json'
    if path.exists():
        saved = json.loads(path.read_text())
        assert saved['settings'] == settings and saved['starts'] == starts
        return saved
    request = dict(settings=settings, starts=starts)
    job = subprocess.run([sys.executable,'-u','judge.py','--k','8','--output-dir',f'results/{name}'],
                         input=json.dumps(request),capture_output=True,text=True,timeout=900)
    if job.returncode:
        raise ValueError(job.stderr[-1000:] or str(job.returncode))
    scores = json.loads(job.stdout.split('SCORES ')[-1])
    assert len(scores['success']) == len(starts)*8
    record = dict(**request,**scores,mean=float(np.mean(scores['success'])))
    save(path,record)
    print(name,record['mean'],flush=True)
    return record

def propose(number, history, feedback, attempt):
    prompt = f"""Design round {number}/{ROUNDS} of a live JAX training algorithm search. No tools. Write actual Python function bodies for replay and loss, plus a concise English hypothesis. Change mechanisms, not just coefficients. Learn from the prior results. Each body is unindented plain code, simple local assignments followed by return, no def, imports, loops, comments or markdown. Use only arithmetic, comparisons, &, |, ~, array indexing and these bare function names: {list(OPS)}. No dots, no array methods. stop means stop_gradient. Always use axis= for reductions. No external state. Inputs: {INPUTS}.
Eight-landmark discrete speaker-listener, shared MLP, 10M steps, sparse reward, discount .9. 30% of training episodes use a scripted random landmark. Evaluation always uses learned actions and no goal labels. More supervision can improve navigation or impair emergent communication. Main goal: increase mean final success, retain substantial drop on message shuffling. Independent holdout is never fed back.
B=32, K=8; use literal 32 and 8. All inputs shape [32] unless specified. Replay returns integer goal indices [32] in 0..7. goal is default CHR reward goal (80% relabel probability when reached); original is logged goal, achieved is first future reached landmark only valid if reached, relabeled and reached are boolean masks. message is logged message id. time is step index. progress scalar 0..1. uniform independent random floats. visits[8,8] recent endpoint counts by message then landmark. distance[32,8,2] relative landmark coordinates. modes[8] maps goals to current canonical message IDs. The trainer recomputes reward, canonical word and TD target after replay.
Loss must return a scalar. q is selected Q, target is TD target, actions[32,5] all Q for replay goal, action integer move ID. all_q[32,8,5] Q values under each goal's canonical message, all_target and all_reward [32,8] for the logged action. velocity[32,2]. active is float mask after first message. semantic and spatial are original-goal CE and displacement MSE under logged inputs, logits[32,8], offsets[32,2]. speaker is the value of the sent word for a randomly sampled landmark, outcome its binary reach label; signaling is negative speaker mutual information scalar. Preserve speaker learning. Default: {REFERENCE}.
Earlier study: switching 25% of positive HER samples to other goals failed confirmation. Consider multi-goal updates retaining positive targets, balanced weighting, progress curricula or geometry-aware losses. Experiment with different principles before refinement. Avoid duplicate code. History: {json.dumps(history)}. Repair feedback: {feedback}"""
    answer = state/f'answer_{number:02}_{attempt}.json'
    command = ['codex','exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check',
               '-s','read-only','-m','gpt-6.2-astra','-c','model_reasoning_effort="xhigh"',
               '--output-schema',str(state/'schema.json'),'-o',str(answer),'-']
    with (state/f'proposer_{number:02}_{attempt}.log').open('w') as log:
        subprocess.run(command,input=prompt,text=True,stdout=log,stderr=log,timeout=360,check=True)
    return json.loads(answer.read_text())

def fingerprint(settings):
    return tuple(ast.dump(ast.parse(settings[name])) for name in INPUTS)

history = []
seen = set()
def remember(record):
    seen.add(fingerprint(record['settings']))
    history.append(dict(**record['settings'],success=record['mean'],shuffled=float(np.mean(record['shuffled']))))

remember(evaluate('development_reference',REFERENCE,development))
for number in range(1, ROUNDS + 1):
    name = f'round_{number:02}'
    proposal_path = state/f'proposal_{number:02}.json'
    feedback = ''
    for attempt in range(5):
        try:
            settings = json.loads(proposal_path.read_text()) if proposal_path.exists() else propose(number,history,feedback,attempt)
            for key in INPUTS:
                compile_rule(key,settings[key])
            if fingerprint(settings) in seen:
                raise ValueError('Duplicate training rules')
            save(proposal_path,settings)
            result = evaluate(name,settings,development)
            remember(result)
            break
        except (SyntaxError,ValueError,TypeError,IndexError,subprocess.SubprocessError) as error:
            feedback = str(error)[-1000:]
            if proposal_path.exists():
                feedback += ' Failed code: '+proposal_path.read_text()
                proposal_path.rename(state/f'rejected_{number:02}_{attempt}.json')
            print(name,'repair',attempt,feedback[:180],flush=True)
    else:
        raise RuntimeError('Proposal retries exhausted')
best = max(history[1:],key=lambda row:row['success'])
chosen = {key:best[key] for key in REFERENCE}
save(state/'frozen_30.json',best)
control = evaluate('confirmation_reference',REFERENCE,confirmation)
candidate = evaluate('confirmation_candidate',chosen,confirmation)
for start in confirmation:
    with np.load(f'results/confirmation_reference/{start}.npz') as first, np.load(f'results/confirmation_candidate/{start}.npz') as second:
        for key in ('seed','goal','initial'):
            np.testing.assert_array_equal(first[key],second[key])
difference = np.array(candidate['success']) - control['success']
draws = np.random.default_rng(7611).choice(difference,(100000,32)).mean(axis=1)
save(state/'summary_30.json',dict(reference=control['mean'],candidate=candidate['mean'],selected=best,
    difference=difference.mean(),ci95=np.quantile(draws,[.025,.975]).tolist(),wins=int((difference>0).sum()),rounds=ROUNDS))
