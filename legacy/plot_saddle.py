"""Render the opening docking illustration from the archived exact return."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
case = next(
    c for c in json.loads((root / 'docking.json').read_text())['cases']
    if c['separation'] == 1.4
)
d = case['separation']
x, y = np.meshgrid(np.linspace(-1.58, 1.58, 499), np.linspace(-.94, .94, 301))
j = .64 * np.exp(-.5 * (x*x + y*y + d*d)) * np.cosh(d*x)
fig, ax = plt.subplots(figsize=(5, 3.22), layout='constrained')
ax.set_facecolor('#f7f8f3')
cc = ax.contour(x, y, j, levels=[.11,.14,.17,.20,.22,case['original'],.26,.28,.30,.32],
                colors='#a2b2ad', linewidths=.75)
ax.clabel(cc, levels=[.26,.30], fmt='J = %.2f', fontsize=7)
for h in case['directions']:
    u, v = case['radius'] * np.array(h)
    ax.annotate('', (u,v), (0,0), arrowprops=dict(arrowstyle='-|>', color='#ae4426', lw=2))
for i in (0, 2):
    u = case['radius'] * case['directions'][i][0]
    ax.annotate('', (u,0), (0,0), arrowprops=dict(arrowstyle='-|>', color='#006b60', lw=2.4))
ax.scatter(0, 0, color='#112d40', s=17, zorder=5)
ax.set(xlim=(-1.58,1.58), ylim=(-.94,.94), xlabel='Horizontal actor parameter', ylabel='Vertical actor parameter')
ax.tick_params(labelsize=8)
fig.savefig(root / 'docking_saddle.png', dpi=260)
