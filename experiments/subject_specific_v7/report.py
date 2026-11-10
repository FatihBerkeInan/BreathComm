"""Summarize every candidate, including failures, and build a reviewable archive."""
from pathlib import Path
import json, hashlib, zipfile
import offline_guard
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run():
    frame = pd.read_csv(HERE/'results/predictions.csv')
    summary = frame.groupby('procedure').correct.agg(['sum', 'size', 'mean'])
    assert summary['size'].eq(144).all()
    by = frame.groupby(['subject', 'procedure']).correct.sum().unstack()
    by.to_csv(HERE/'results/by_subject.csv')
    keys = ['subject', 'round', 'position']
    base = frame[frame.procedure == 'baseline']
    changes = {}
    best_fixed = summary.drop(index=['baseline', 'selected', 'conservative'])['sum'].idxmax()
    methods = ['baseline', 'conservative', 'selected', best_fixed]
    for method in methods:
        p = base.merge(frame[frame.procedure == method], on=keys, suffixes=('_base', '_new'))
        fixed = int((~p.correct_base & p.correct_new).sum())
        broken = int((p.correct_base & ~p.correct_new).sum())
        changes[method] = dict(corrected=fixed, regressed=broken,
            exact_paired_p=float(binomtest(fixed, fixed+broken, .5).pvalue) if fixed+broken else 1.)
    (HERE/'results/paired_changes.json').write_text(json.dumps(changes, indent=2))
    table = '| Procedure | Correct / 144 | Accuracy |\n| --- | ---: | ---: |\n'
    for k in methods:
        row = summary.loc[k]
        table += f"| {k} | {int(row['sum'])}/144 | {100*row['mean']:.1f}% |\n"
    per = '| Subject | V4 belt | Conservative | Selected | Best fixed (exploratory) |\n| --- | ---: | ---: | ---: | ---: |\n'
    for subject, row in by.iterrows():
        per += f'| {subject} | {row.baseline}/24 | {row.conservative}/24 | {row.selected}/24 | {row[best_fixed]}/24 |\n'
    gain = int(summary.loc['conservative', 'sum']-summary.loc['baseline', 'sum'])
    decision = ('Conservative training-selected V7 improves this development comparison by '
                f'{gain} trials. Keep V4 intact pending new-session confirmation.') if gain > 0 else (
                'Keep V4 belt as the working default. The conservative training-selected V7 policy did not improve it.')
    report = f'''# Subject-specific V7: regularized belt classifiers

{decision}

{table}

The best fixed row was identified after examining aggregate outer-fold results. Its score is exploratory and subject to selection bias. It is not an independently validated winner or a deployable selection policy.

{per}

## Comparison

Six subjects, 24 words each. Each outer fold trains on two rounds and tests the remaining round. All 144 trials are counted, including weak belt responses. P003 remains excluded under the existing cohort policy; its raw files are retained. No spirometer, EMG, actual test word, trial position, or round identity enters the new classifiers. The preserved V4 belt component uses its existing belt-only model. Within-window time is normalized to phase, as in V4.

There are three representations (original causal waveform; quantile-normalized curve and derivative; cumulative excursion and curve), each with six classifiers: ridge, RBF SVM, diagonal residual metric, shrinkage covariance residual metric, nearest example, and soft training-quality-weighted matching. Each is also mixed with V4 at 25%, 50%, and 75%, giving 18 standalone challengers and 54 hybrids. The grid was written before execution. No second grid was tuned after reading these results.

Training-quality weights use only the training belt span, clipped to a narrow range. No test is rejected, and no example is excluded. Covariance metrics learn repeated-word nuisance variation only from training repetitions, with 80% identity shrinkage; one-example inner training uses identity. This difference in training size can limit how well the inner comparison ranks those metrics.

Training-selected policy chooses the highest inner-validation correct count, ties favoring V4. Conservative policy switches only with at least two more inner-validation correct predictions. As in V6, V4 breath settings were optimized on the two outer training rounds before supplying its inner scores. Thus those inner baseline scores are an optimized reference, not an independent estimate. Outer test labels never select a fold's policy. The fixed aggregate winner is explicitly reported separately.

## Limits and decision

These same six recordings have been explored repeatedly. Even a higher outer-fold development score needs new recordings to demonstrate generalization. Only two training repetitions per word are available per outer fold. Normalization and covariance learning cannot recover absent belt responses.

Paired corrected/regressed counts and unadjusted exact binomial comparisons are in results/paired_changes.json. These are descriptive, do not account for correlated within-subject trials or repeated research, and do not establish a confirmed gain. Acquisition, V4 defaults, old models, and raw files remain unchanged.

## Reproduce and inspect

Run evaluate.py from the original BreathComm project to rebuild the comparison. It reuses the preserved V6 baseline fold bundles and original local recordings. models/ contains the fitted V7 fold bundles with their baseline components; predict.score_bundle accepts signal dictionaries without labels. A held-round bundle is a research model, not a model trained on every available round. Open inspect_v7.ipynb for the full ranking and subject comparison. All 324 challenger model reloads were checked numerically, and all 144 baseline predictions match the V4 reference.
'''
    (HERE/'RESULTS.md').write_text(report, encoding='utf-8')
    (HERE/'README.md').write_text(decision+'\n\nSee RESULTS.md and inspect_v7.ipynb. This is a separate research candidate; existing working code remains unchanged.\n')
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(report),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root/'results/predictions.csv').exists():\n    root = root/'experiments/subject_specific_v7'\npredictions = pd.read_csv(root/'results/predictions.csv')\naccuracy = predictions.groupby('procedure').correct.agg(['sum','size','mean'])\naccuracy.sort_values('sum', ascending=False)"),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/by_subject.csv').set_index('subject')[[\n    'baseline', 'conservative', 'selected', "+repr(best_fixed)+"]]"),
        nbformat.v4.new_code_cell("# All baseline mistakes, including weak-response subjects.\npredictions.query(\"procedure == 'baseline' and not correct\")")
    ])
    nbformat.write(notebook, HERE/'inspect_v7.ipynb')
    files = {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py', '.csv', '.joblib'] and '__pycache__' not in p.parts}
    (HERE/'manifest.json').write_text(json.dumps(dict(version='subject_specific_v7',
        best_fixed_exploratory=best_fixed, conservative_gain_trials=gain, sha256=files), indent=2))
    archive = ROOT/'subject_specific_v7_results.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in HERE.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p, str(Path('subject_specific_v7')/p.relative_to(HERE)))
    print(table)
    print(archive, archive.stat().st_size)


if __name__ == '__main__':
    run()
