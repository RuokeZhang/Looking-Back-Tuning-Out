from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def values(file,key):
    rows=[json.loads(line) for line in (root/file).read_text().splitlines()]
    assert len(rows)==12
    v=np.array([[r[key] for r in seed if r['n']==32] for seed in rows])
    return v.mean(0),v.std(0,ddof=1)/len(v)**.5
fig,ax=plt.subplots(figsize=(6.1,3.6),layout='constrained')
x=np.arange(4)
for file,key,label,color,dx in [('dock.jsonl','learned','One training spacing','#b45935',-.10),('diverse.jsonl','learned','Six training spacings','#18786a',0),('dock.jsonl','curvature','Curvature rule','#354c76',.10)]:
    m,e=values(file,key)
    ax.errorbar(x+dx,m,yerr=e,fmt='o',label=label,color=color,capsize=3)
ax.axhline(0,color='.5',linewidth=.8);ax.set_xticks(x,['0.8','1.0','1.4','1.9'])
ax.set_xlabel('Test socket offset');ax.set_ylabel('One-step return gain (points)')
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=9)
fig.savefig(root/'spacing.png',dpi=180)
