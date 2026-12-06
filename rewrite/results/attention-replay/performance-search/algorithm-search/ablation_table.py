"""Build the Section 5 table after both matched ablations finish."""
import json
from pathlib import Path

directory = Path('state') if Path('state').exists() else Path('results')
studies = [json.loads((directory / f'ablation_k{k}.json').read_text()) for k in (3, 8)]
rows = [
    ('chr', 'CHR'),
    ('action', 'CHR + action ranking'),
    ('message', 'CHR + message ranking'),
    ('both', 'CHR + both rankings'),
    ('guided', 'CHR + supervision and exploration'),
    ('guided_both', 'Same + both rankings'),
]
for k, study in zip((3, 8), studies):
    assert study['k'] == k and study['seeds'] == 32 and 'interaction' in study['contrasts']
    assert all(len(study['arms'][key]['by_seed']) == 32 for key, _ in rows)
lines = [
    r'\begin{table}[t]',
    r'\caption{Final success (\%) on discrete speaker--listener with a shared MLP. Each column uses 32 fresh paired seeds and 10M steps per seed. The last two rows add original-goal supervision and scripted navigation to a uniformly sampled landmark in 30\% of training episodes. Evaluation uses only the learned policy.}',
    r'\label{tab:ranking-ablation}',
    r'\centering\small',
    r'\begin{tabular}{@{}lrr@{}}',
    r'\toprule',
    r'Training rule & $K=3$ & $K=8$ \\',
    r'\midrule',
]
for key, label in rows:
    if key == 'guided':
        lines.append(r'\midrule')
    cells = [f"{100 * study['arms'][key]['success']:.1f}" for study in studies]
    lines.append(' & '.join([label, *cells]) + r' \\')
lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
output = directory / 'ablation_table.tex'
temporary = output.with_suffix('.part')
temporary.write_text('\n'.join(lines) + '\n')
temporary.replace(output)
