"""Report task accuracy separately from prescribed-template resemblance."""
from pathlib import Path
import json,zipfile,hashlib
import offline_guard
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score
import nbformat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAMES={
    'belt_top_v4':'Current top belt-only V4',
    'belt_emg_v4':'Current belt + EMG V4',
    'spiro_v4_matched':'Measured spirometer, matched V4',
    'spiro_generic_selected':'Measured spirometer, nested waveform selection',
    'belt_generic_selected':'Belt, nested waveform selection',
    'spiro_fixed_mean_l1':'Measured spirometer, fixed waveform matcher',
    'belt_fixed_mean_l1':'Belt, fixed waveform matcher',
    'reconstructed_spiro_crossfit_l1_500ms':'Reconstructed spirometer, cross-fitted matcher (500 ms)',
    'spiro_template_correlation':'Measured spirometer, fixed template correlation',
    'spiro_template_adc_mse':'Measured spirometer, fixed template ADC error'}


def run():
    verification=json.loads((HERE/'verification.json').read_text())
    subjects=json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    predictions=pd.concat([pd.read_csv(HERE/'results'/f'{s}_predictions.csv') for s in subjects],ignore_index=True)
    template=pd.concat([pd.read_csv(HERE/'results'/f'{s}_template_metrics.csv') for s in subjects],ignore_index=True)
    assert predictions.groupby('procedure').size().eq(144).all()
    assert not predictions.duplicated(['subject','round','position','procedure']).any()
    predictions.to_csv(HERE/'results/all_predictions.csv',index=False)
    template.to_csv(HERE/'results/all_template_metrics.csv',index=False)
    scores=predictions.groupby('procedure').correct.agg(['sum','size','mean'])
    scores['accuracy_percent']=100*scores['mean']
    for procedure,q in predictions.groupby('procedure'):
        scores.loc[procedure,'macro_f1']=f1_score(q.actual,q.predicted,average='macro')
    scores.to_csv(HERE/'results/word_accuracy.csv')
    by=predictions.groupby(['subject','procedure']).correct.sum().unstack()
    by.to_csv(HERE/'results/word_accuracy_by_subject.csv')
    paired=[]
    rng=np.random.default_rng(17082026)
    for base_name,new_name in [('belt_top_v4',k) for k in scores.index if k!='belt_top_v4']+[
            ('spiro_fixed_mean_l1','reconstructed_spiro_crossfit_l1_500ms')]:
        a=predictions[predictions.procedure==base_name]
        b=predictions[predictions.procedure==new_name]
        q=a.merge(b,on=['subject','round','position'],suffixes=('_base','_new'))
        assert len(q)==144 and (q.actual_base==q.actual_new).all()
        gained=int((~q.correct_base&q.correct_new).sum())
        lost=int((q.correct_base&~q.correct_new).sum())
        difference=q.assign(difference=q.correct_new.astype(int)-q.correct_base.astype(int)).groupby('subject').difference.mean()
        boot=difference.to_numpy()[rng.integers(0,len(difference),(20000,len(difference)))].mean(1)
        lo,hi=np.quantile(boot,[.025,.975])*100
        paired.append(dict(baseline=base_name,candidate=new_name,corrected=gained,regressed=lost,
            accuracy_difference_pp=100*float(difference.mean()),subject_bootstrap_low_pp=float(lo),
            subject_bootstrap_high_pp=float(hi),descriptive_trial_mcnemar_p=float(binomtest(gained,gained+lost,.5).pvalue) if gained+lost else 1.))
    pd.DataFrame(paired).to_csv(HERE/'results/paired_word_comparisons.csv',index=False)
    aggregate=[]
    for (delay,sensor),q in template.groupby(['delay_seconds','sensor']):
        aggregate.append(dict(delay_seconds=delay,sensor=sensor,n_words=len(q),valid_correlations=int(q.r.notna().sum()),
            mean_word_r=float(q.r.mean()),calibration_normalized_rmse=float(np.sqrt(q.normalized_mse.mean()))))
    agreement=pd.DataFrame(aggregate)
    agreement.to_csv(HERE/'results/template_agreement.csv',index=False)
    subject_template=template.groupby(['subject','delay_seconds','sensor']).agg(mean_word_r=('r','mean'),normalized_mse=('normalized_mse','mean'))
    subject_template['normalized_rmse']=np.sqrt(subject_template.normalized_mse)
    subject_template.to_csv(HERE/'results/template_agreement_by_subject.csv')
    q=template[template.delay_seconds==.5].pivot(index=['subject','round','position'],columns='sensor',values=['mse_adc','r'])
    lower_mse=int((q['mse_adc']['reconstructed_spiro']<q['mse_adc']['measured_spiro']).sum())
    higher_corr=int((q['r']['reconstructed_spiro']>q['r']['measured_spiro']).sum())
    word_table='| Procedure | Correct / 144 | Accuracy |\n| --- | ---: | ---: |\n'
    order=['belt_top_v4','belt_emg_v4','spiro_v4_matched','spiro_generic_selected',
           'spiro_template_correlation','spiro_template_adc_mse',
           'spiro_fixed_mean_l1','belt_fixed_mean_l1','reconstructed_spiro_crossfit_l1_500ms','belt_generic_selected']
    for key in order:
        row=scores.loc[key]
        word_table+=f"| {NAMES[key]} | {int(row['sum'])}/144 | {row.accuracy_percent:.1f}% |\n"
    per='| Subject | Top belt | Belt + EMG | Spiro matched V4 | Spiro template correlation | Reconstructed matcher |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
    for s,row in by.iterrows():
        per+=f'| {s} | {row.belt_top_v4}/24 | {row.belt_emg_v4}/24 | {row.spiro_v4_matched}/24 | {row.spiro_template_correlation}/24 | {row.reconstructed_spiro_crossfit_l1_500ms}/24 |\n'
    tt='| Reconstruction delay | Compared signal | Mean word-template correlation | Calibration-normalized RMSE |\n| --- | --- | ---: | ---: |\n'
    for row in agreement.itertuples():
        tt+=f'| {int(1000*row.delay_seconds)} ms | {row.sensor} | {row.mean_word_r:.3f} | {100*row.calibration_normalized_rmse:.1f}% |\n'
    p0=next(r for r in paired if r['baseline']=='belt_top_v4' and r['candidate']=='spiro_v4_matched')
    direct=int(scores.loc['spiro_v4_matched','sum'])
    top=int(scores.loc['belt_top_v4','sum'])
    direction='outperformed' if direct>top else 'matched' if direct==top else 'underperformed'
    report=f'''# Spirometer word prediction and template agreement

## Answer

The measured-spirometer matched-V4 decoder {direction} the preserved top belt model in this development dataset: {direct}/144 versus {top}/144. Task accuracy and closeness to a prescribed waveform are separate outcomes. These tests do not establish that the wearable model measures respiratory physiology better than a clinical reference.

## Word prediction

{word_table}

{per}

Six subjects, 24 instructed word trials each, with three rounds of eight words. Every outer test holds out one full round from that person; model and hyperparameter selection uses only the other two rounds. The matched-V4 experiment substitutes measured spirometer for belt in the same processing and classifier architecture, with fresh training-round-only selection. The preserved belt-only and belt+EMG predictions are copied exactly from the earlier V4 comparison. EMG was not an input to the matched spirometer output; the reused system also computes unused components internally.

The generic six-candidate waveform family is evaluated identically for spirometer and belt: class-mean L1, nearest L1, ridge, RBF SVM at C=1/10, and small bounded-shift matching. Its selection is nested within each outer training set. Fixed L1 rows are a clean matched sensor control. Fixed template rules compare the observed sensor waveform to ALL eight configured candidates, either by Pearson correlation or by ADC MSE; they never select the actual test-word template using its label. Those fixed rules require the configured codebook and baseline calibration, with no labeled word examples. They are reported separately, not selected after the test as a new validated deployment policy.

Word features use only sensor samples inside the known presentation window. No true test word, trial order, position, phase label or clock enters a classifier. The intended word is used as the supervised label and to score correctness. This measures recognition of instructed breathing codes, not spontaneous communication or independently verified executed-word intent. Chance is 12.5%. All 144 retained-cohort trials are counted.

For matched spirometer V4 versus top belt, the paired changes are {p0['corrected']} corrected and {p0['regressed']} regressed trials. A six-subject cluster bootstrap estimates the accuracy difference as {p0['accuracy_difference_pp']:+.1f} percentage points, with a descriptive 95% interval [{p0['subject_bootstrap_low_pp']:+.1f}, {p0['subject_bootstrap_high_pp']:+.1f}]. Exact trial-level McNemar summaries are supplied as descriptive values; neighboring trials are not guaranteed independent and six people provide weak population-level precision. Multiple development comparisons were made, so these summaries do not establish a confirmatory superiority claim.

## Reconstruction-to-word control

The 500 ms reconstruction row uses a fixed L1 word classifier, matched to the fixed measured-spirometer and belt controls. For EACH outer fold, each training round is reconstructed by a regressor fitted only on the other outer-training round. The held-out test round is reconstructed using the two outer-training rounds and the preserved V2 model selection. Test spirometry never trains either stage. Reusing the previous all-round out-of-fold reconstructions to train the word classifier would have leaked outer-test spirometry through the reconstruction model; that shortcut was not used.

This row adds 500 ms acquisition latency and has only a fixed waveform word matcher, so it does not establish the maximum attainable accuracy of a reconstruction-based system. Its regressor settings were optimized for waveform MSE, not word accuracy. A valid claim about reconstruction being unnecessary is limited to whether it improves this implemented task pipeline. No universal conclusion that reconstruction is useless follows.

## Template agreement

{tt}

Each comparison uses the same word-window timestamps for the original and reconstructed sensor. The template is the saved calibrated sin-squared inspiration-pulse waveform at its original scheduled start. No lag fitting, warping, test-target amplitude scaling, or peak alignment is performed. Results include 144 word windows per row. Correlation is averaged across word windows; undefined correlations are counted in the CSV rather than silently treated as perfect. RMSE includes every window and is normalized by the participant's saved calibration amplitude, not by the observed test signal's amplitude. The percentage is a signal-error scale, not percentage accuracy.

At 500 ms delay, reconstruction has lower template ADC MSE on {lower_mse}/144 windows and higher template correlation on {higher_corr}/144 windows. The two metrics can disagree: amplitude shrinkage can lower squared error while losing breath shape or timing. Means for all six subjects and exact per-window results are retained, so the earlier best-subject plot is not being used as a population summary.

## What can be concluded

- Among these tested pipelines, the tables answer which sensor better recognizes the instructed codes on these recordings. Fresh independent sessions are needed to confirm the ordering.
- Template agreement measures compliance with the intended command. The prescribed template is not a measurement of the breathing actually executed. A device can correctly measure a deviation from the instruction.
- A smoother or amplitude-shrunk reconstruction may look closer to the instruction while discarding genuine respiratory variation. That is not proof of more accurate airflow measurement.
- Spirometry standards concern measured flow/volume and lung-function outcomes, calibration and maneuver quality. This experiment uses inspiration-only ADC recordings, not calibrated clinical airflow/volume validation. It therefore cannot establish superiority over a clinical gold standard. See the official ATS/ERS technical statement: https://pmc.ncbi.nlm.nih.gov/articles/PMC6794117/ .
- Direct word prediction may make intermediate waveform reconstruction unnecessary for a particular communication implementation if it performs better and reduces latency. Reconstruction may still serve waveform interpretation, sensor validation or other physiological endpoints.

## Limits and reproducibility

These are repeatedly explored, same-person, same-session development recordings, not an unseen-person or new-session test. P003 remains excluded under the existing user-directed cohort policy because of belt quality; all source files are retained. Since that exclusion was based on belt quality, do not extend the present sensor ranking to every collected participant without a separate sensitivity analysis. No other person or weak trial is omitted.

Exact predictions, confusion inputs, per-trial template errors, source hashes, nested selections and fitted spirometer fold models are included. Verification replayed {verification['replayed_word_predictions']} word predictions from the saved models and checked that the top belt/belt+EMG reference predictions match earlier results. Sources and working defaults remain unchanged. Open inspect_comparison.ipynb or run run_evaluation.bat from the original project. Reproduction requires the original raw recordings and saved V2 reconstruction models, which are not duplicated in this archive. The copied source modules are retained alongside the new benchmark code.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8')
    (HERE/'README.md').write_text(f'Measured-spirometer matched V4: {direct}/144. Top belt: {top}/144. Read RESULTS.md for limitations and separate template-agreement metrics.\n')
    notebook=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(report),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nroot=Path.cwd()\nif not (root/'results/word_accuracy.csv').exists():\n    root=root/'experiments/spirometer_word_benchmark'\naccuracy=pd.read_csv(root/'results/word_accuracy.csv')\naccuracy.sort_values('accuracy_percent',ascending=False)"),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/word_accuracy_by_subject.csv')"),
        nbformat.v4.new_code_cell("pd.read_csv(root/'results/template_agreement.csv')"),
        nbformat.v4.new_code_cell("# Every fixed scheduled-template comparison, including poor trials.\ntrials=pd.read_csv(root/'results/all_template_metrics.csv')\ntrials.query('delay_seconds == .5').head(12)"),
        nbformat.v4.new_code_cell("# Confusion matrix for the matched spirometer V4 model.\npredictions=pd.read_csv(root/'results/all_predictions.csv')\nq=predictions.query(\"procedure == 'spiro_v4_matched'\")\npd.crosstab(q.actual,q.predicted)")])
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type=='code':compile(cell.source,'<notebook>','exec')
    nbformat.write(notebook,HERE/'inspect_comparison.ipynb')
    (HERE/'manifest.json').write_text(json.dumps(dict(cohort=subjects,classification_trials=144,
        spirometer_input='spiro_signal',reconstructed_input='belt-only V2, 500 ms delayed',
        clinical_gold_standard_superiority_not_established=True,
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}),indent=2))
    archive=ROOT/'spirometer_word_benchmark_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in HERE.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(Path('spirometer_word_benchmark')/p.relative_to(HERE)))
    print(word_table)
    print(tt)
    print('500ms windows with lower MSE:',lower_mse,'higher correlation:',higher_corr)
    print(archive,archive.stat().st_size)


if __name__=='__main__':run()
