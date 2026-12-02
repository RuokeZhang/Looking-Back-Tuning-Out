"""Render analytic level sets and the recorded GPU docking experiment."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

root=Path(__file__).resolve().parent
results=json.loads((root/'docking.json').read_text())['cases']
case=next(r for r in results if r['separation']==1.4)
e=np.asarray(case['directions']); d=case['separation']; step=case['radius']
def score(x,y):
    return .64*np.exp(-.5*(x*x+y*y+d*d))*np.cosh(d*x)
fig, axs = plt.subplots(1, 2, figsize=(7.3, 3.1), layout='constrained')
ax=axs[0];moves=step*(e[:,None,:]+e[None,:,:])/2;delta=100*(score(moves[...,0],moves[...,1])-score(0,0))
ax.imshow(delta,cmap='RdBu',norm=TwoSlopeNorm(vmin=-6,vcenter=0,vmax=2))
for i in range(4):
    for j in range(4):
        ax.text(j,i,f'{delta[i,j]:+.1f}' if abs(delta[i,j])>.01 else '0',ha='center',va='center',fontsize=9,color='white' if delta[i,j]<-4 else '#1d2e32')
for i,j in enumerate(case['best_permutation']):
    ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,ec='#054e43',fc='none',lw=2))
ax.set(xticks=range(4),yticks=range(4),xticklabels=['1','2','3','4'],yticklabels=['1','2','3','4'],xlabel='Second achieved label',ylabel='First achieved label')
ax.set_title('A   Return change by pair (points)',loc='left',fontsize=10,fontweight='bold')
ax=axs[1]
for key,label,col in [('independent','Independent pairs','#9f4d37'),('cancel transverse','Cancel transverse motion','#087662')]:
    ax.plot([v['separation'] for v in results],[100*v['methods'][key]['mean_delta'] for v in results],color=col,lw=2,marker='o',ms=3.5,label=label)
ax.axhline(0,color='#333',lw=.8)
ax.axvline(1,ls=':',color='#444',lw=.8)
ax.set(xlabel='Socket offset / effective noise scale',ylabel='Expected return change (points)')
ax.set_title('B   From a maximum to a saddle',loc='left',fontsize=10,fontweight='bold')
ax.legend(fontsize=7,frameon=False,loc='lower right')
for ax in axs: ax.tick_params(labelsize=8)
for ext in ('png','pdf'):
    fig.savefig(root/f'docking_pairs.{ext}',dpi=220,bbox_inches='tight')
