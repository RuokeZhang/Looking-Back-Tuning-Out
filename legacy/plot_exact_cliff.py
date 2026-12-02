"""Plot exact simplex-model results. No simulator or learned-critic data are used."""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def counts(total, slots):
    if slots == 1:
        yield (total,)
    else:
        for first in range(total+1):
            yield from ((first, *row) for row in counts(total-first, slots-1))


def gain(row, m):
    k = sum(row)
    difference = m*m*(m*sum(v*v for v in row)-k*k)
    return ((m-1)*k*k-difference)/((m-1)*k*k)/(8*m**3)


def summarize(k, m):
    best = -math.inf
    successful = 0.0
    for row in counts(k, m):
        g = gain(row, m)
        best = max(best, g)
        if g > 0:
            successful += math.factorial(k)/math.prod(math.factorial(n) for n in row)/m**k
    return 100*best, 100*successful


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.1, 3.4), layout='constrained')
    ks = np.arange(1, 9)
    for m, color in [(3, '#07665b'), (4, '#884d2e'), (6, '#56539b')]:
        values = np.array([summarize(k, m) for k in ks])
        a.plot(ks, values[:,0], '-o', color=color, ms=4, label=f'{m} distinct goals needed')
        b.plot(ks, values[:,1], '-o', color=color, ms=4, label=f'{m} needed')
    a.axhline(0, color='#607176', lw=.9)
    b.axhline(0, color='#607176', lw=.9)
    a.set(xlabel='Relabels averaged into one update', ylabel='Best return change (points)',
          xticks=ks, title='Best equal-weight grouping')
    b.set(xlabel='Relabels averaged into one update', ylabel='Improving independent groups (%)',
          xticks=ks, ylim=(-1.3, max(39, b.get_ylim()[1])), title='Independent grouping')
    a.legend(frameon=False, fontsize=8, loc='lower right')
    b.legend(frameon=False, fontsize=8, loc='upper left')
    for ax in (a, b):
        ax.spines[['top','right']].set_visible(False)
    root = Path(__file__).resolve().parent
    fig.savefig(root/'exact_grouping_cliff.png', dpi=210)
    fig.savefig(root/'exact_grouping_cliff.pdf')


if __name__ == '__main__':
    main()
