import json, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
    rows=[json.loads(line) for line in (root/name).read_text().splitlines()]
    assert len(rows)==12
    return rows
def summarize(rows):
    keys=('learned','curvature','fixed','oracle','shuffled','random')
    print(' '.join(f'{k}={statistics.mean(r[k] for r in rows):.4f}' for k in keys))
    diffs=[r['learned']-r['curvature'] for r in rows]
    print('paired difference SE',statistics.stdev(diffs)/len(rows)**.5)
dock=read('dock.jsonl')
for i,row in enumerate(dock[0]):
    print(row['spacing'],row['n'],end=' ')
    summarize([seed[i] for seed in dock])
print('pendulum')
summarize(read('pend.jsonl'))
print('Six training offsets')
diverse=read('diverse.jsonl')
for i,row in enumerate(diverse[0]):
    print(row['spacing'],row['n'],end=' ')
    summarize([seed[i] for seed in diverse])
