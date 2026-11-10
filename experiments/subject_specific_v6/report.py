"""Freeze successful and unsuccessful tests; keep original model recommended."""
from pathlib import Path
import json,hashlib,zipfile,platform
import numpy as np,pandas as pd,scipy,sklearn,nbformat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from processing import read_recording
from methods import SPECS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run():
    cohort=json.loads((ROOT/'analysis_cohort.json').read_text());subjects=cohort['included_subjects']
    frame=pd.concat([pd.read_csv(HERE/'results'/f'{s}_predictions.csv') for s in subjects],ignore_index=True)
    capture=pd.concat([pd.read_csv(HERE/'results'/f'{s}_capture_predictions.csv') for s in subjects],ignore_index=True)
    assert frame.groupby('procedure').size().eq(144).all();assert capture.groupby('policy').size().eq(144).all();assert 'P003' not in set(frame.subject)
    frame.to_csv(HERE/'results/all_predictions.csv',index=False);capture.to_csv(HERE/'results/all_capture_predictions.csv',index=False)
    summary=frame.groupby('procedure').correct.agg(['sum','size','mean']);summary['accuracy_percent']=summary['mean']*100;summary.to_csv(HERE/'results/accuracy.csv')
    cs=capture.groupby('policy').correct.agg(['sum','size','mean']);cs['accuracy_percent']=100*cs['mean'];cs.to_csv(HERE/'results/capture_accuracy.csv')
    by=frame[frame.procedure.isin(['baseline','baseline_combined','selected','conservative'])].groupby(['subject','procedure']).correct.sum().unstack();by.to_csv(HERE/'results/accuracy_by_subject.csv')
    old=pd.read_csv(ROOT/'unified_v4/results/predictions.csv');checks=0
    for procedure,reference in [('baseline','adaptive_belt'),('baseline_combined','adaptive_combined')]:
        a=frame[frame.procedure==procedure];b=old[(old.procedure==reference)&old.subject.isin(subjects)];paired=a.merge(b,on=['subject','round','position'],suffixes=('_v6','_v4'));assert len(paired)==144;assert (paired.predicted_v6==paired.predicted_v4).all();checks+=len(paired)
    quality=[]
    for subject in subjects:
        data=read_recording(next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*')))
        for r in data['rows']:
            s=r['signal'];span=float(np.percentile(s['belt_rawlow'],95)-np.percentile(s['belt_rawlow'],5));quality.append(dict(subject=subject,round=r['round'],position=r['position'],actual=r['word'],belt_robust_span=span,low_response_flag=span<100))
    quality=pd.DataFrame(quality);quality.to_csv(HERE/'results/low_response_diagnostic.csv',index=False)
    q=frame[frame.procedure=='baseline'].merge(quality,on=['subject','round','position','actual']);flagged=q[q.low_response_flag];accepted=q[~q.low_response_flag]
    qc=dict(threshold_ADC=100,exploratory_not_selected_policy=True,flagged_n=len(flagged),flagged_correct=int(flagged.correct.sum()),accepted_n=len(accepted),accepted_correct=int(accepted.correct.sum()),accepted_accuracy=float(accepted.correct.mean()),coverage=float(len(accepted)/144),all_trial_accuracy=float(q.correct.mean()),note='Diagnostic only. No trial was excluded or re-recorded. Accepted-only accuracy is NOT overall model improvement.')
    (HERE/'results/quality_coverage_diagnostic.json').write_text(json.dumps(qc,indent=2))
    keys=['baseline','baseline_combined','conservative','selected','duration_selected','hsmm_selected','alignment_selected','rocket_selected','quality_emg'];names=['V4 belt, preserved','V4 combined, preserved','Conservative challenger selection','Aggressive challenger selection','Duration/ordinal family + waveform','Semi-Markov family + waveform','Alignment family + waveform','Convolution family + waveform','Trial-level EMG gate']
    table='| Procedure | Correct / 144 | Accuracy |\n| --- | ---: | ---: |\n'
    for key,name in zip(keys,names):row=summary.loc[key];table+=f"| {name} | {int(row['sum'])}/144 | {row['accuracy_percent']:.1f}% |\n"
    ct='| Capture policy | Correct / 144 | Accuracy |\n| --- | ---: | ---: |\n'
    for key,name in [('0','Original window'),('1','Add 1 second of rest'),('2','Add 2 seconds of rest'),('adaptive','Extend when original endpoint is active'),('selected','Training-selected capture'),('conservative','Conservative capture selection')]:
        row=cs.loc[key];ct+=f"| {name} | {int(row['sum'])}/144 | {row['accuracy_percent']:.1f}% |\n"
    per='| Subject | V4 belt | Conservative V6 | Aggressive V6 |\n| --- | ---: | ---: | ---: |\n'
    for subject,row in by.iterrows():per+=f'| {subject} | {int(row.baseline)}/24 | {int(row.conservative)}/24 | {int(row.selected)}/24 |\n'
    report='''# Subject-specific V6 research comparison

## Decision

Keep the original V4 belt model as the recommended system. None of the tested fixed alternatives, waveform hybrids, training-selected challenger strategies or capture extensions exceeded its held-out 110/144 (76.4%). Original belt+EMG remains 108/144 (75.0%). This experiment does not establish that the research directions can never help, only that these implemented versions did not improve this small dataset. No production/acquisition code or V4 saved model was replaced.

'''+table+'''
'''+per+'''
## Scope and evaluation

Six retained subjects, 24 trials each. P003 is retained but excluded under analysis_cohort.json because its belt stayed near its lower floor. Each outer fold trains on two rounds (16 words) from one subject and tests on their third (8 words). Training-round validation chooses challengers and mixture weights. Challenger selection never uses outer test labels. Ties favor the original baseline; the conservative rule requires at least two additional correct inner-validation predictions before switching.

The frozen V4 baseline uses its existing optimized breath settings and mixture weights, selected from the outer training rounds. These same settings supply its inner scores, so those inner baseline scores are an optimized training-validation reference, not an independent performance estimate. Outer test predictions remain held out. All these recordings have already been explored repeatedly; new sessions are needed to confirm a developmental gain. Exact V4 parity checked on 288 belt/combined predictions. No subject or bad trial was silently discarded.

## Methods implemented

- Adaptive local-baseline, hysteresis breath boundaries versus original peak-width candidates.
- Duration-aware ordered candidate-triplet decoding with continuous target durations, measured gaps, peak intervals and small/medium/large probabilities.
- Two-threshold ordinal models versus ordinary multinomial logistic models. Actual per-template compressed duration is used in timing regression.
- A seven-state explicit-duration semi-Markov model: rest/breath/rest/breath/rest/breath/rest; empirical subject emission amplitude and duration ratios. This deliberately simple HSMM may underfit waveform details.
- Narrow-band DTW (one/two frames at 64 samples) and bounded onset shifts. This is whole-word constrained alignment, not a completed breath-by-breath alignment implementation.
- Independent compact ROCKET-style random-convolution features; independent MiniRocket-inspired fixed 84-kernel transforms with training-derived quantile biases. These are reduced local implementations, NOT the official MiniRocket/MultiRocket library or a reproduction of its benchmark results. MultiRocket itself was not installed/tested.
- Small one-frame shifts/noise augmentation on training waveforms, preserving event order.
- Relative breath height/area/duration and candidate sequence matching.
- Trial-level EMG margin/quality gate, plus belt-only fallback.
- Every challenger alone and mixed at 25%/50% with V4 belt evidence. Eighteen standalone challenger configurations. Full exact results in accuracy.csv; training choices in each subject's selection JSON. Family rows above are chosen using training validation and may include a waveform hybrid.

## Capture-window experiment

Visual inspection found some breaths still rising at the end of P004 word windows. Capture was therefore extended into the immediately following recorded rest only, never the next word preview; candidate maximum extra latency is two seconds. Raw files and original timestamps were not edited. Extending requires extra recorded time and answers a different latency question.

'''+ct+'''
Extra capture sometimes fixes an individual prediction, but harms aggregate accuracy. More recorded rest can change phase normalization or admit unrelated movement. It is not a successful overall fix here.

## Why improvement was difficult

P004 and P005 account for 25 of 34 V4 belt errors. In P005, some word repetitions are nearly flat around 270 counts, while other repetitions of that same word show thousand-count excursions. For example, MORE round 1 and NO round 2 have little respiratory belt structure in the plotted examples. Relative normalization can amplify small fluctuations into apparent peaks; the adaptive detector does not repair absent signal. P004 examples contain missing/merged peaks and markedly different responses between repetitions. These observations suggest acquisition/behavior variability contributes; they do not establish a particular hardware cause.

Only two training examples per word are available in an outer fold, and one in each inner training fold. Complex models and selection among many candidates can be unstable. Large convolution feature sets, duration models trained on uncertain boundaries, and shape alignment that changes informative timing can therefore lose to the simple original hybrid. These are explanations consistent with the observations, not separately proven causal ablations.

Boundary plots are a VISUAL audit, not manually verified onset/offset ground truth. No formal breath-boundary accuracy is claimed, and the published BreathFinder algorithm was not installed/reproduced. Training breath labels are inferred from intended templates and are not verified executed breaths.

## Next useful work

Manually annotate a small set of ambiguous training breaths and compare boundaries to the recorded spirometer as a training/diagnostic reference. Keep held-out spirometer data out of model inference. Add a prospective capture quality check and re-record weak examples rather than label normalized noise. Collect additional independent rounds/sessions, particularly for P004/P005, with consistent belt setup and clearer breathing-code execution. Do not further exclude P005 without a separate documented decision.

An exploratory fixed low-response threshold (3 Hz belt 95th-minus-5th percentile below 100 ADC counts) is recorded in quality_coverage_diagnostic.json. This is a diagnostic, not a fitted or deployed rejection policy. Any accepted-only accuracy must be reported with coverage; all-trial model accuracy remains 110/144.

## Files and reproducibility

inspect_v6.ipynb: interactive results, confusion matrix and boundary examples. evaluate.py --subject SUBJECT: reproduce model comparison. evaluate_capture.py --subject SUBJECT: capture test. verify.py checks the dynamic programs and reloads all 18 held-round bundles. report.py rebuilds this report and archive. Subject model bundles reproduce held-out decisions; they are not new deployment defaults. Source/data hashes and exact choices are saved. Initial 13-candidate search preserved under results/iteration1; final search expands to 18. Both searches used these same development recordings.

Research foundations: [BreathFinder](https://doi.org/10.2147/NSS.S468431), [Soft-DTW](https://proceedings.mlr.press/v70/cuturi17a.html), [MultiRocket](https://doi.org/10.1007/s10618-022-00844-1), [ordinal regression](https://jmlr.org/papers/v18/15-495.html). Proposed applications and negative results here are specific to our implementation/data.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8');(HERE/'README.md').write_text('# Subject-specific V6 research\n\nNo measured improvement over V4 belt 76.4%. Keep V4 as default. Read RESULTS.md and open inspect_v6.ipynb for results and boundary diagnostics. P003 remains excluded and retained.\n',encoding='utf-8')
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
    (HERE/'manifest.json').write_text(json.dumps(dict(version='subject_specific_v6',subjects=subjects,cohort=cohort,standalone_candidates={k:list(v) for k,v in SPECS.items()},source_hashes=source_hashes,baseline_reference_matches=checks,recommended='unchanged V4 belt',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),indent=2))
    fig,ax=plt.subplots(figsize=(10,4));selected=summary.loc[keys];ax.bar(np.arange(len(keys)),selected.accuracy_percent,color=['#238b62']+['#9bacbe']*8);ax.set(xticks=np.arange(len(keys)),xticklabels=['V4 belt','V4 both','Conservative','Aggressive','Duration','HSMM','Alignment','Convolution','EMG gate'],ylim=(0,100),ylabel='Held-out-round accuracy (%)');ax.tick_params(axis='x',labelrotation=30);fig.tight_layout();fig.savefig(HERE/'figures/comparison.png',dpi=160);plt.close(fig)
    versions=ROOT/'MODEL_VERSIONS.md';text=versions.read_text(encoding='utf-8')
    if '## Subject-specific V6' not in text:versions.write_text(text+'\n\n## Subject-specific V6\n\nResearch comparison in experiments/subject_specific_v6. P003 excluded and retained. Eighteen challengers, waveform hybrids, training-selected conservative/aggressive strategies and rest-only capture extensions tested on 144 held-out trials. No gain: original V4 belt 110/144 (76.4%) remains best; conservative 109/144 (75.7%), aggressive 108/144 (75.0%). V4 combined 108/144 (75.0%). Poorly repeatable/near-flat P004/P005 examples documented. Original V4/acquisition preserved. See RESULTS.md, exact predictions and verification.\n',encoding='utf-8')
    archive=ROOT/'subject_specific_v6_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT/'analysis_cohort.json','analysis_cohort.json')
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path('subject_specific_v6')/p.relative_to(HERE))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(table);print(ct);print('QC diagnostic',qc);print('Archive',archive.stat().st_size,'bytes')

if __name__=='__main__':run()
