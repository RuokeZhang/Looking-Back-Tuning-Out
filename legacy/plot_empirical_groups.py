"""Plot held-out results by group size with seed-clustered confidence intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


METHODS = (
    ('curvature', 'Curvature-selected partition', '#07665b'),
    ('random_partition', 'Random partition (same marginals)', '#56539b'),
    ('independent', 'Independent HER', '#895532'),
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('result', type=Path, nargs='+')
    p.add_argument('--out',type=Path,required=True)
    cfg = p.parse_args()
    runs = [json.loads(f.read_text()) for f in cfg.result]
    all_records = [r for run in runs for r in run['records']]
    names = sorted(set(r['task'] for r in all_records))
    fig, axs = plt.subplots(3,len(names),figsize=(4.6*len(names),8.1),
                            squeeze=False,layout='constrained')
    rng = np.random.default_rng(63025)
    for col, task in enumerate(names):
        records = [r for r in all_records if r['task']==task]
        ks = sorted(map(int,records[0]['by_size']))
        by_seed = {}
        for rec in records:
            by_seed.setdefault(rec['seed'],[]).append(rec['by_size'])
        bootstrap = rng.integers(len(by_seed),size=(3000,len(by_seed)))
        for ax,metric in zip(axs[:,col], ('good_fraction','gain_over_ordinary','gain_over_random')):
            choices = METHODS[:1] if metric == 'gain_over_random' else METHODS
            def coordinate(group, name):
                methods = group['methods']
                if metric == 'gain_over_random':
                    return methods[name]['gain_over_staying']-methods['random_partition']['gain_over_staying']
                return methods[name][metric]
            for name,label,color in choices:
                v = 100*np.array([[np.mean([coordinate(r[str(k)],name) for r in block])
                                   for k in ks] for block in by_seed.values()])
                mean=v.mean(0)
                lo,hi=np.quantile(v[bootstrap].mean(1),[.025,.975],axis=0)
                ax.plot(ks,mean,'-o',label=label,color=color)
                if len(by_seed)>1:
                    ax.fill_between(ks,lo,hi,color=color,alpha=.13)
            ax.set(xticks=ks)
            ax.spines[['top','right']].set_visible(False)
        axs[0,col].set(title=f'{task} · {len(by_seed)} seeds',ylim=(-1,101))
        axs[1,col].axhline(0,color='#607176',lw=.8)
        axs[2,col].axhline(0,color='#607176',lw=.8)
        axs[2,col].set(xlabel='Relabels averaged into one update')
    axs[0,0].set_ylabel('Groups beating both references (%)')
    axs[1,0].set_ylabel('Gain over ordinary replay (points)')
    axs[2,0].set_ylabel('Gain over matched random (points)')
    axs[0,-1].legend(frameon=False,fontsize=8,loc='best')
    cfg.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(cfg.out,dpi=210)


if __name__=='__main__':
    main()
