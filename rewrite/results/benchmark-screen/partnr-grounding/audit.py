import gzip,json
from pathlib import Path

root=Path('llawco/LLawCo_partnr/data/datasets/partnr_episodes/v0_0')
plans=json.load(open('grounding/plans12.json'))['plans']
def counts(rows):
    types=[]
    for row in rows:
        predicates={p['function_name'] for p in row['evaluation_propositions']}
        spatial='is_next_to' in predicates
        temporal=any(c['type']=='TemporalConstraint' and c['args']['dag_edges'] for c in row['evaluation_constraints'])
        heterogeneous=bool(predicates & {'is_clean','is_dirty','is_powered_on','is_powered_off','is_filled','is_empty'})
        types.append([not any([spatial,temporal,heterogeneous]),spatial,temporal,heterogeneous])
    return dict(episodes=len(rows),scenes=len({r['scene_id'] for r in rows}),**dict(zip(['unconstrained','spatial','temporal','heterogeneous'],map(sum,zip(*types)))))
report={}
for split in ['train_2k','val']:
    with gzip.open(root/(split+'.json.gz')) as stream:
        rows=json.load(stream)['episodes']
    report[split]=counts(rows)
selected=[r for r in rows if r['episode_id'] in plans]
report['placement']=counts(selected)
report['first12']=counts(selected[:12])
print(json.dumps(report,indent=2))

import random
with gzip.open(root/'train_2k.json.gz') as stream:
    train=json.load(stream)['episodes']
val_scenes={r['scene_id'] for r in rows}
eligible=[r for r in train if r['scene_id'] not in val_scenes]
by_scene={s:counts([r for r in eligible if r['scene_id']==s]) for s in sorted({r['scene_id'] for r in eligible})}
totals=counts(eligible)
rng=random.Random(42)
def deviation(scenes):
    return sum((sum(by_scene[s][k] for s in scenes)/totals[k]-.2)**2 for k in totals if k!='scenes')
dev=set(min((rng.sample(list(by_scene),7) for _ in range(5000)),key=deviation))
manifest={}
for name,scenes in [('fit',set(by_scene)-dev),('development',dev),('excluded_overlap',val_scenes & {r['scene_id'] for r in train})]:
    subset=[r for r in train if r['scene_id'] in scenes]
    manifest[name]=dict(scene_ids=sorted(scenes),counts=counts(subset))
assert sum(v['counts']['episodes'] for v in manifest.values())==2000
assert not dev & val_scenes
Path('grounding/proposed_split.json').write_text(json.dumps(manifest,indent=2))
