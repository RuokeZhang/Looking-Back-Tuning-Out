"""Summarize completed seed groups, keeping all comparisons paired by seed."""
import argparse
import json
from pathlib import Path

import numpy as np


def interval(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    draws = np.random.default_rng(30691).choice(values, (10000, len(values)), replace=True)
    return dict(mean=float(values.mean()), ci95=np.quantile(draws.mean(1), [.025, .975]).tolist(), seeds=len(values))


def outcomes(row, mask, habitual, radius, condition):
    distances = row[condition][mask]
    alternate = row['alternate'][mask]
    hits = distances < radius
    overlap = hits.sum(1) > 1
    # Count overlap separately to preserve the original denominator.
    unique = hits.sum(1) == 1
    indices = distances.argmin(1)
    outcome = dict(alternate=unique & (indices == alternate), habitual=unique & (indices == habitual),
                   other=unique & (indices != habitual) & (indices != alternate), none=~hits.any(1), overlap=overlap)
    return {key: float(value.mean()) if len(value) else np.nan for key, value in outcome.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    settings = json.loads((directory / 'settings.json').read_text())
    radius = settings['args']['radius']
    arms = ['prefix', 'keep', 'listener', 'speaker', 'both', 'fresh']
    metrics = {arm: [] for arm in arms}
    seed_ids = []
    for chunk in sorted(path for path in directory.iterdir() if path.is_dir()):
        if not all((chunk / f'{arm}.npz').exists() for arm in arms):
            continue
        data = {}
        for arm in arms:
            with np.load(chunk / f'{arm}.npz') as archive:
                data[arm] = dict(archive)
            np.testing.assert_array_equal(data[arm]['seed'], data['prefix']['seed'])
        for index, seed in enumerate(data['prefix']['seed']):
            seed_ids.append(int(seed))
            counts = data['prefix']['calibration_counts'][index]
            habitual = int(counts.argmax()) if counts.max() and (counts == counts.max()).sum() == 1 else -1
            for arm in arms:
                row = {key: value[index] for key, value in data[arm].items() if value.ndim}
                final = row['final']
                item = dict(success=final[1], message_use=final[1]-final[3], replay_mi=row['mi'][-1, 1],
                            follow=final[5], valid_habit=float(habitual >= 0))
                different_words = row['words'][row['goal']] != row['words'][row['alternate']]
                eligible = different_words & (row['alternate'] != habitual) & (habitual >= 0)
                item['different_word_fraction'] = different_words.mean()
                item['eligible_fraction'] = eligible.mean()
                for condition in ('ordinary', 'changed', 'midswap'):
                    for key, value in outcomes(row, eligible, habitual, radius, condition).items():
                        item[f'{condition}_{key}'] = value
                hits = row['ordinary'] < radius
                conflict = (row['initial'].argmin(1) != habitual) & (habitual >= 0)
                unique = hits.sum(1) == 1
                reached = row['ordinary'].argmin(1)
                for label, match in [('habit', reached == habitual), ('nearest', reached == row['initial'].argmin(1))]:
                    item[f'conflict_{label}'] = (match & unique)[conflict].mean() if conflict.any() else np.nan
                metrics[arm].append(item)
    if not seed_ids:
        raise SystemExit('No fully paired groups yet.')
    assert len(set(seed_ids)) == len(seed_ids)
    paired = [left['success'] - right['success'] for left, right in zip(metrics['listener'], metrics['speaker'])]
    summary = {arm: {key: interval([x[key] for x in records]) for key in records[0]} for arm, records in metrics.items()}
    print(json.dumps(dict(seeds=seed_ids, listener_minus_speaker=interval(paired), arms=summary), indent=2))


if __name__ == '__main__':
    main()
