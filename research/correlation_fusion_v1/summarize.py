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


def plot_word_accuracy(report, path):
    """Match the original publication figure's paired-dot layout and styling."""
    accuracy = report.groupby(['subject', 'method']).correct.mean().unstack() * 100
    values = accuracy[METHODS[:3]].to_numpy()
    labels = ['Belt', 'Belt + EMG', 'EMG']
    colors = ['#0072B2', '#D55E00', '#009E73']
    style = {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
             'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
             'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
             'svg.fonttype': 'none', 'savefig.facecolor': 'white'}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(90 / 25.4, 85 / 25.4), layout='constrained')
        jitter = np.random.default_rng(13).uniform(-.12, .12, len(values))
        for offset, row in zip(jitter, values):
            ax.plot(np.arange(3) + offset, row, color='.70', lw=.55, alpha=.45, zorder=1)
        for i, (column, color) in enumerate(zip(values.T, colors)):
            ax.scatter(i + jitter, column, s=22, facecolor=color, edgecolor='white',
                       lw=.45, alpha=.85, zorder=2)
            ax.errorbar(i + .23, column.mean(), yerr=column.std(ddof=1), fmt='D',
                        color='black', ms=4, capsize=3, lw=1.2, zorder=4)
        ax.set_xticks(range(3), labels)
        ax.set_xlim(-.35, 2.4)
        ax.set_ylabel('Word accuracy (%)')
        ax.set_title('Word decoding', loc='left', fontweight='bold')
        ax.grid(axis='y', color='.91', lw=.55)
        ax.set_axisbelow(True)
        ax.set_ylim(-5, 120)
        ax.axhline(12.5, color='.45', ls='--', lw=.8)
        ax.set_yticks([0, 25, 50, 75, 100])
        for i, column in enumerate(values.T):
            ax.text(i, 115, f'{column.mean():.1f}%', ha='center', fontsize=9, fontweight='bold')
        fig.savefig(path, dpi=600, bbox_inches='tight', pad_inches=.07)
        plt.close(fig)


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
    plot_word_accuracy(report, figures / 'word-accuracy-paired.svg')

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
