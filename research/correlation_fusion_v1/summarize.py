"""Generate aggregate tables and figures from saved correlation-fusion predictions."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ['belt_correlation', 'new_correlation_fusion', 'emg_template_only', 'original_combined_hybrid']
LABELS = ['Belt template', 'Belt + EMG fusion', 'EMG template', 'Previous hybrid']
WORDS = ['YES', 'NO', 'HELP', 'WATER', 'STOP', 'PAIN', 'MORE', 'BATHROOM']
REPEATS = {'S15': 'S07', 'S12': 'S09'}


def paired_test(differences):
    values = np.asarray(differences, dtype=float)
    observed = abs(values.sum())
    nonzero = values[np.abs(values) > 1e-10]
    extreme = sum(abs(np.dot(signs, nonzero)) >= observed - 1e-9
                  for signs in product((-1, 1), repeat=len(nonzero)))
    return values.mean(), extreme / 2**len(nonzero)


def summarize(source, output):
    output.mkdir(parents=True, exist_ok=True)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    predictions = pd.read_csv(source / 'predictions.csv')
    weights = pd.read_csv(source / 'selected_weights.csv')
    keys = ['subject', 'round', 'position']
    assert len(predictions) == 18 * 24 * 4
    assert not predictions.duplicated(keys + ['method']).any()
    assert predictions.groupby(keys).actual.nunique().eq(1).all()
    assert predictions.correct.eq(predictions.actual.eq(predictions.predicted)).all()
    assert len(weights) == 54 and not weights.duplicated(['subject', 'held_round']).any()
    report = predictions[predictions.subject.ne('S13')]
    counts = report.groupby('method').correct.sum().reindex(METHODS)
    assert list(counts) == [342, 350, 95, 317]
    summary = []
    tests = []
    for name, frame in [('Reporting cohort', report), ('All recordings', predictions)]:
        accuracy = frame.groupby(['subject', 'method']).correct.mean().unstack() * 100
        for method in METHODS:
            rows = frame[frame.method.eq(method)]
            summary.append(dict(cohort=name, method=method, recording_ids=len(accuracy),
                                correct=int(rows.correct.sum()), trials=len(rows),
                                mean_accuracy_pct=accuracy[method].mean(), sd_pct=accuracy[method].std()))
        for unit, values in [('Recording ID', accuracy), ('Repeat recordings grouped', accuracy.groupby(accuracy.index.map(lambda key: REPEATS.get(key, key))).mean())]:
            for baseline in [METHODS[0], METHODS[3]]:
                diff, p = paired_test(values[METHODS[1]] - values[baseline])
                tests.append(dict(cohort=name, unit=unit, n=len(values), method=METHODS[1],
                                  comparator=baseline, mean_difference_pp=diff, exact_p=p))
    for start in range(0, len(tests), 2):
        first, second = sorted(tests[start:start+2], key=lambda row: row['exact_p'])
        first['holm_p'] = min(1, 2 * first['exact_p'])
        second['holm_p'] = max(first['holm_p'], second['exact_p'])
    summary = pd.DataFrame(summary)
    summary.to_csv(output / 'accuracy.csv', index=False)
    pd.DataFrame(tests).to_csv(output / 'paired-tests.csv', index=False)
    weight_counts = weights.loc[weights.subject.ne('S13'), 'EMG_weight'].value_counts().reindex([0, .1, .25, .5, .75, 1], fill_value=0)
    assert weight_counts.sum() == 51 and weight_counts.loc[0] == 40
    weight_counts.rename_axis('emg_weight').rename('folds').to_csv(output / 'emg-weights.csv')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8.8, 4.2), layout='constrained')
    data = summary.iloc[:4]
    pos = np.arange(4)
    colors = ['#246c99', '#a9500b', '#05785e', '#677384']
    ax.barh(pos, data.mean_accuracy_pct, color=colors, height=.58)
    ax.errorbar(data.mean_accuracy_pct, pos, xerr=data.sd_pct, fmt='none', color='#202a38', capsize=4)
    for i, row in enumerate(data.itertuples()):
        ax.text(107, i, f'{row.mean_accuracy_pct:.1f}%', va='center', fontweight='bold')
    ax.axvline(12.5, linestyle='--', color='#606978', lw=1)
    ax.set(yticks=pos, yticklabels=LABELS, xlim=(0, 119), xticks=np.arange(0,101,20),
           xlabel='Word accuracy (%)', title='Held-out word accuracy across 17 recording IDs')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    fig.savefig(figures / 'accuracy.svg')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout='constrained')
    bars = ax.bar(range(len(weight_counts)), weight_counts, color='#a9500b', width=.55)
    ax.bar_label(bars, padding=3)
    ax.set(xticks=range(len(weight_counts)), xticklabels=[f'{value:g}' for value in weight_counts.index],
           ylim=(0, 47), xlabel='Selected EMG weight', ylabel='Held-out folds',
           title='Training selected zero EMG weight in 40 of 51 folds')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(figures / 'emg-weights.svg')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6), layout='constrained')
    matrices = []
    for method, label, ax in zip(METHODS, LABELS, axes):
        rows = report[report.method.eq(method)]
        matrix = pd.crosstab(rows.actual, rows.predicted).reindex(index=WORDS, columns=WORDS, fill_value=0)
        assert matrix.sum(axis=1).eq(51).all()
        assert np.trace(matrix) == counts[method]
        matrices.append(matrix.rename_axis('actual').assign(method=method).reset_index())
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=51)
        ax.set(title=label, xticks=range(8), yticks=range(8), xlabel='Predicted word')
        ax.set_xticklabels(WORDS, rotation=55, ha='right', fontsize=8)
        ax.set_yticklabels(WORDS, fontsize=8)
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, str(value), ha='center', va='center', fontsize=8, color='white' if value > 28 else '#18283d')
    axes[0].set_ylabel('Actual word')
    fig.savefig(figures / 'confusion-matrices.svg')
    plt.close(fig)
    pd.concat(matrices).to_csv(output / 'confusion-counts.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
