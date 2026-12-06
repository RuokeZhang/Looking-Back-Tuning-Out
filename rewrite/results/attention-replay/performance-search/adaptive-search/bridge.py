"""Relay typed proposals to a remote experiment without moving login credentials."""
import io
import json
import shlex
import subprocess
import tarfile
import time

from proposer import prompt_for

def serve(args, root):
    remote = shlex.quote(args.remote_dir)
    ssh = ['ssh', *args.ssh_option, args.ssh_host]
    def call(command, data=None):
        for attempt in range(3):
            result = subprocess.run(ssh + ['cd ' + remote + ' && ' + command], input=data, capture_output=True, timeout=90)
            if result.returncode == 0:
                return result.stdout
            if result.returncode != 255 or attempt == 2:
                raise RuntimeError(result.stderr.decode()[-600:])
            time.sleep(3)
    runtime = shlex.quote(args.runtime)
    call(f"""mkdir -p state && if ! test -f state/summary.json; then (flock -n 9 || exit 0; touch state/ACTIVE; trap 'rm -f state/ACTIVE' EXIT; timeout 3h {runtime} -u harness.py --mailbox --runtime {runtime} --remote-dir {remote} --output state || touch state/FAILED) 9>state/lock >state/job.log 2>&1 </dev/null & fi""")
    reference = dict(semantic=.1, spatial=.1, guide=.3, alternate=0., task_guidance=0., coverage=0)
    schema = dict(type='object',properties={'hypothesis':{'type':'string'}, **{k:{'type':'number'} for k in reference}},required=['hypothesis',*reference],additionalProperties=False)
    schema_file = root / 'proposal-schema.json'
    schema_file.write_text(json.dumps(schema))
    deadline = time.monotonic() + 10860
    sent = set()
    while time.monotonic() < deadline:
        state = call("if test -f state/summary.json; then echo DONE; elif test -f state/FAILED; then tail -6 state/job.log; elif test -f state/request.json; then cat state/request.json; else echo WAIT; fi").decode().strip()
        if state == 'DONE':
            archive = call('tar czf - state/*.json')
            with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as bundle:
                for entry in bundle:
                    name = entry.name.removeprefix('state/')
                    if entry.isfile() and '/' not in name and name.endswith('.json'):
                        (root/name).write_bytes(bundle.extractfile(entry).read())
            return
        if state != 'WAIT':
            info = json.loads(state)
            number, attempt = info['number'], info['attempt']
            assert type(number) is int and 1 <= number <= 20 and type(attempt) is int and 0 <= attempt < 3
            if (number,attempt) not in sent:
                history = []
                for row in info['history']:
                    settings = {k:float(row['settings'][k]) for k in reference}
                    history.append(dict(settings=settings,mean=float(row['mean']),shuffled=float(row['shuffled'])))
                prompt = prompt_for(reference, {'mean':float(info['baseline'])},history,number,attempt)
                name = f'answer_{number:02}_{attempt}.json'
                answer = root / name
                if not answer.exists():
                    command = ['codex','exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check','-s','read-only','-m','gpt-6.2-astra','-c','model_reasoning_effort="xhigh"','--output-schema',str(schema_file),'-o',str(answer),'-']
                    with (root / f'proposer_{number:02}_{attempt}.log').open('w') as log:
                        subprocess.run(command,input=prompt,text=True,stdout=log,stderr=log,check=True,timeout=300)
                proposal = json.loads(answer.read_text())
                assert set(proposal) == {'hypothesis',*reference} and isinstance(proposal['hypothesis'],str)
                call(f'cat >state/{name}.part && mv state/{name}.part state/{name}',json.dumps(proposal).encode())
                sent.add((number,attempt))
                print('Remote round',number,'proposed',flush=True)
        time.sleep(10)
    raise TimeoutError('Remote search exceeded budgeted runtime')
