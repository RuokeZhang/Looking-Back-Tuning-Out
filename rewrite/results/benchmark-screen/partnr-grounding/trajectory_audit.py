"""Compare logged action queues with reconstructed identities, never feeding labels to the agents."""
import json
from pathlib import Path

root = Path(__file__).parent
runs = json.loads((root/'execution.json').read_text())
original = json.loads((root/'queued_actions.json').read_text())
checks = json.loads((root/'trace_check.json').read_text())
assert len(checks) == len(runs) == len(original) == 12
report = []
for run,check in zip(runs,checks):
    episode = run['id']
    assert episode == check['id']
    queues = original[episode]
    assert queues == check['queues']
    goals = {}
    for goal in check['required']:
        assert len(goal['objects']) == goal['number'] == 1
        obj = goal['objects'][0]
        assert obj not in goals
        goals[obj] = goal['targets']
    choices = {}
    for uid,queue in enumerate(queues):
        for action in queue:
            obj,relation,destination,_,_ = action.split(', ')
            assert relation == 'on' and obj not in choices
            choices[obj] = destination
        assert [a for u,a,response in run['replies'] if u == uid] == queue[:sum(u == uid for u,_,_ in run['replies'])]
    assert all(reply == 'Successful execution!' for _,_,reply in run['replies'])
    assert choices.keys() <= goals.keys()
    omitted = sorted(goals.keys()-choices.keys())
    wrong_type,wrong_instance,compatible = [],[],[]
    for obj,dest in choices.items():
        if dest in goals[obj]:
            compatible.append(obj)
        elif any(t.rsplit('_',1)[0] == dest.rsplit('_',1)[0] for t in goals[obj]):
            wrong_instance.append(obj)
        else:
            wrong_type.append(obj)
    rooms = check['rooms']
    wrong_room = [obj for obj in wrong_instance
                  if rooms[choices[obj]] not in {rooms[target] for target in goals[obj]}]
    report.append(dict(wrong_room_among_wrong_instances=wrong_room,id=episode,queue_matches_reconstruction=True,transmission_unchanged=check['unchanged'],omitted=omitted,wrong_type=wrong_type,wrong_instance=wrong_instance,compatible=compatible,unconfirmed=len(choices)-len(run['replies']),success=run['success'],completion=run['completion']))
print(json.dumps(report,indent=2))
