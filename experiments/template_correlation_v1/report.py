"""A complete template-correlation comparison, without selecting on outer-test labels."""
import json,hashlib,zipfile
import offline_guard
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import nbformat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def run():
    verification=json.loads((HERE/'verification.json').read_text())
    subjects=json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    frame=pd.concat([pd.read_csv(HERE/'results'/f'{s}_predictions.csv') for s in subjects],ignore_index=True)
    assert frame.groupby('procedure').size().eq(144).all()
    frame.to_csv(HERE/'results/all_predictions.csv',index=False)
    summary=frame.groupby('procedure').correct.agg(['sum','size','mean'])
    summary['accuracy_percent']=100*summary['mean']
    summary.to_csv(HERE/'results/accuracy.csv')
    by=frame.groupby(['subject','procedure']).correct.sum().unstack()
    by.to_csv(HERE/'results/accuracy_by_subject.csv')
    comparisons=[];rng=np.random.default_rng(20261110)
    base=frame[frame.procedure=='reference_top_belt_v4']
    for method in summary.index:
        q=base.merge(frame[frame.procedure==method],on=['subject','round','position'],suffixes=('_base','_new'))
        assert len(q)==144 and (q.actual_base==q.actual_new).all()
        fixed=int((~q.correct_base&q.correct_new).sum());broken=int((q.correct_base&~q.correct_new).sum())
        per_subject=q.assign(difference=q.correct_new.astype(int)-q.correct_base.astype(int)).groupby('subject').difference.mean().to_numpy()
        bootstrap=per_subject[rng.integers(0,6,(20000,6))].mean(1)
        lo,hi=np.quantile(bootstrap,[.025,.975])*100
        comparisons.append(dict(procedure=method,corrected=fixed,regressed=broken,
            accuracy_difference_pp=100*float(per_subject.mean()),subject_bootstrap_low_pp=float(lo),subject_bootstrap_high_pp=float(hi),
            descriptive_mcnemar_p=float(binomtest(fixed,fixed+broken,.5).pvalue) if fixed+broken else 1.))
    pd.DataFrame(comparisons).to_csv(HERE/'results/paired_changes.csv',index=False)
    labels={
      'reference_top_belt_v4':'Preserved top V4 belt model',
      'direct_level_lag0.0':'Direct belt level, exact unshifted template rule',
      'direct_derivative_lag0.0':'Belt derivative, unshifted template rule',
      'direct_positive_derivative_lag0.0':'Positive belt derivative, unshifted template rule',
      'direct_training_selected':'Direct belt, training-selected representation/offset',
      'previous_belt_reconstruction_corr_0ms':'Previous belt reconstruction + correlation, immediate',
      'previous_belt_reconstruction_corr_250ms':'Previous belt reconstruction + correlation, 250 ms',
      'previous_belt_reconstruction_corr_500ms':'Previous belt reconstruction + correlation, 500 ms',
      'belt_reconstructed_corr_word_selected':'Belt reconstruction + correlation, word-selected settings',
      'combined_reconstructed_corr_mse_0ms':'Belt + EMG reconstruction + correlation, immediate',
      'combined_reconstructed_corr_mse_250ms':'Belt + EMG reconstruction + correlation, 250 ms',
      'combined_reconstructed_corr_mse_500ms':'Belt + EMG reconstruction + correlation, 500 ms',
      'combined_reconstructed_corr_word_selected':'Belt + EMG reconstruction + correlation, word-selected settings',
      'reference_measured_spiro_template_corr':'Measured spirometer + correlation reference'}
    table='| Procedure | Correct / 144 | Accuracy |\n| --- | ---: | ---: |\n'
    for method,label in labels.items():
        row=summary.loc[method];table+=f"| {label} | {int(row['sum'])}/144 | {row.accuracy_percent:.1f}% |\n"
    per='| Subject | V4 belt | Direct selected correlation | Previous reconstruction, 250 ms | Belt + EMG reconstruction, word-selected |\n| --- | ---: | ---: | ---: | ---: |\n'
    for subject,row in by.iterrows():
        per+=f'| {subject} | {row.reference_top_belt_v4}/24 | {row.direct_training_selected}/24 | {row.previous_belt_reconstruction_corr_250ms}/24 | {row.combined_reconstructed_corr_word_selected}/24 |\n'
    direct=next(r for r in comparisons if r['procedure']=='direct_training_selected')
    selections=[]
    for subject in subjects:selections.extend(json.loads((HERE/'results'/f'{subject}_selection.json').read_text()))
    (HERE/'results/all_selections.json').write_text(json.dumps(selections,indent=2))
    settings=pd.DataFrame([dict(subject=s['subject'],held_round=s['held_round'],choice=s['chosen']) for s in selections if s['procedure']=='direct_training_selected'])
    settings.to_csv(HERE/'results/direct_choices.csv',index=False)
    report=f'''# Template correlation on belt and reconstructed spirometry

The direct belt rule with training-selected representation and template timing offset scored 111/144 (77.1%), versus preserved V4 belt 110/144 (76.4%). This is one additional correct trial, not an established generalizable improvement. Reconstruction-to-template correlation did not exceed the 76.4% reference in this experiment. Keep the working V4 default intact pending fresh-session confirmation.

{table}

{per}

## Direct template-correlation matching

The exact spirometer rule was first applied to the 3 Hz filtered belt level: correlate the observed word waveform with every one of the eight saved calibrated sin-squared inspiration templates and choose the largest Pearson correlation. This exact unshifted level rule does not fit a word classifier. The derivative and positive-derivative variants emphasize belt change rather than level. Derivatives use a fixed 80 ms smoothing scale on the full known word window.

Before execution, the comparison declared three representations (level, derivative, positive derivative) and five fixed template offsets (0, -0.5, +0.25, +0.5, +1 seconds). For each outer held-out round, the selected direct policy chooses the representation/offset with the highest correct count on the OTHER two rounds (16 trials); ties follow the declared order. Because these rules have no other fitted parameters, those training trials serve as the validation set for that choice. The test labels never choose the representation or offset. All fixed variants, including poor ones, remain in accuracy.csv.

An offset changes the template within the already-recorded word window; it is not extra acquisition latency and does not shift the recorded waveform. It is fixed from training when predicting the held-out round. There is no test-word-specific best-lag search, time warping, amplitude fitting, or selection of the true template from a test label. Every test evaluates all eight candidate words. Known presentation windows and configured personalized templates are required, as in the previous benchmark.

## Reconstruction routes

First, the fixed correlation decoder was applied to the existing held-round belt-to-spirometer reconstructions at 0/250/500 ms. No new supervised word classifier is fitted to those outputs, so the old held-round reconstructions can be reused without the extra cross-fitting needed for a learned second-stage word classifier.

Second, new belt-only and belt+EMG reconstructions compare four algorithms (ridge alpha 100, original boosted trees, rich-dynamics boosted trees, fast-filter boosted trees) and three delays (0/250/500 ms). Each outer fold trains on two rounds and tests the third. Each inner regression trains on one outer-training round and predicts the other. Reconstruction inputs are sensor-derived features; spirometer targets and intended words from the outer test round are excluded from all fitting and selection.

The fixed-latency rows select the regression algorithm by inner waveform MSE. A separate word-selected policy chooses algorithm AND latency by inner word-classification accuracy. Only then is that regressor fitted on both outer-training rounds and applied to the held-out round. Delayed reconstruction at acquisition time t+delay estimates spirometer y(t), and correlation uses the original target time. These models require paired training spirometry; fixed template correlation at test time does not require measured test spirometry.

## How much better is 77.1%?

The direct selected policy corrected {direct['corrected']} V4 errors and introduced {direct['regressed']} new errors, for a net gain of one word. The descriptive six-subject cluster-bootstrap 95% interval for the accuracy difference is [{direct['subject_bootstrap_low_pp']:+.1f}, {direct['subject_bootstrap_high_pp']:+.1f}] percentage points. The exact trial-level paired binomial/McNemar value is {direct['descriptive_mcnemar_p']:.3f}; correlated within-person trials and repeated development comparisons limit its interpretation. These results do not establish that the new rule is reliably superior.

The recordings have already been used in many development experiments. No test winner was silently substituted as a deployed model. The 15 fixed direct variants and the reconstruction grid were written before this experiment ran. Independent sessions are needed to distinguish a real gain from development-set variability. The direct and reconstructed methods predict after a full known word presentation, not from arbitrary continuous speech or early breathing intention. All six retained subjects and all 144 trials are counted; P003 remains excluded under the existing policy and its raw samples are retained.

## Files and verification

inspect_template_correlation.ipynb provides readable result tables, per-subject scores, exact training choices and paired changes. results/ includes every prediction and all eight correlation scores, selected reconstructed curves, and source/input hashes. models/ includes every evaluated reconstruction policy needed for replay. verify.py replayed {verification['all_word_predictions_replayed']} word decisions and checked {verification['training_only_selections_checked']} training-only selections across {verification['reloaded_outer_model_bundles']} saved model bundles. Raw recordings and earlier results remained unchanged. Reproduction requires the original raw recordings and preserved V2/word-benchmark result files, which are not duplicated here. Run run_evaluation.bat from the original project.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8')
    (HERE/'README.md').write_text('Best training-selected direct correlation: 111/144 (77.1%), only one more than V4. No reconstruction route beat V4. Read RESULTS.md before interpreting the development gain.\n')
    notebook=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(report),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nroot=Path.cwd()\nif not (root/'results/accuracy.csv').exists():\n    root=root/'experiments/template_correlation_v1'\naccuracy=pd.read_csv(root/'results/accuracy.csv')\naccuracy.sort_values('accuracy_percent',ascending=False)"),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/accuracy_by_subject.csv')[[\n 'subject','reference_top_belt_v4','direct_training_selected',\n 'previous_belt_reconstruction_corr_250ms','combined_reconstructed_corr_word_selected']]"),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/direct_choices.csv')"),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/paired_changes.csv').query(\"procedure == 'direct_training_selected'\")"),
        nbformat.v4.new_code_cell("# All exact per-trial correlation scores and predictions.\npredictions=pd.read_csv(root/'results/all_predictions.csv')\npredictions.query(\"procedure == 'direct_training_selected'\")")])
    nbformat.validate(notebook)
    for c in notebook.cells:
        if c.cell_type=='code':compile(c.source,'<notebook>','exec')
    nbformat.write(notebook,HERE/'inspect_template_correlation.ipynb')
    (HERE/'manifest.json').write_text(json.dumps(dict(subjects=subjects,trials_per_procedure=144,
        direct_candidates=15,reconstruction_algorithms=4,reconstruction_added_delays_s=[0,.25,.5],
        defaults_unchanged=True,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}),indent=2))
    archive=ROOT/'template_correlation_v1_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in HERE.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(Path('template_correlation_v1')/p.relative_to(HERE)))
    print(table)
    print(json.dumps(direct,indent=2))
    print(archive,archive.stat().st_size)


if __name__=='__main__':run()
