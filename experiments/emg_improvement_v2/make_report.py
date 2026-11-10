from pathlib import Path
import hashlib,itertools,json,pickle,zipfile
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def run():
    old=pd.read_csv(HERE/'baseline_v1/new_recordings_predictions.csv')
    new=pd.read_csv(HERE/'v2_final_predictions.csv')
    aliases={'EMG_robust_fixed':'EMG','Belt_timing_fixed':'Respiratory belt','Combined_training_selected':'Belt + EMG'}
    summary=[];subject_rows=[]
    for procedure,name in aliases.items():
        a=old[old.inputs==name];b=new[new.procedure==procedure]
        merged=a.merge(b,left_on=['subject_folder','round','position'],right_on=['subject','round','position'],suffixes=('_v1','_v2'))
        assert len(merged)==168 and (merged.actual_v1==merged.actual_v2).all()
        summary.append(dict(inputs=name,v1_correct=int(merged.correct_v1.sum()),v2_correct=int(merged.correct_v2.sum()),n=168,
            v1_accuracy=100*merged.correct_v1.mean(),v2_accuracy=100*merged.correct_v2.mean()))
    scores=pd.DataFrame(summary);scores['gain_percentage_points']=scores.v2_accuracy-scores.v1_accuracy
    scores.to_csv(HERE/'comparison_summary.csv',index=False)
    for subject in new.subject.unique():
        row=[subject]
        for procedure,name in aliases.items():
            a=old[(old.subject_folder==subject)&(old.inputs==name)].correct.sum()
            b=new[(new.subject==subject)&(new.procedure==procedure)].correct.sum()
            row.extend([f'{100*a/24:.1f}%',f'{100*b/24:.1f}%'])
        subject_rows.append(row)
    subject_table=table(['Subject','EMG V1','EMG V2','Belt V1','Belt V2','Combined V1','Combined V2'],subject_rows)
    overall=table(['Inputs','V1','V2 candidate','Gain'],[[r.inputs,f'{r.v1_accuracy:.1f}% ({r.v1_correct}/168)',
        f'{r.v2_accuracy:.1f}% ({r.v2_correct}/168)',f'+{r.gain_percentage_points:.1f} points'] for r in scores.itertuples()])
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
    ax.bar(x-.18,scores.v1_accuracy,.36,label='V1',color='#b0b6c0')
    bars=ax.bar(x+.18,scores.v2_accuracy,.36,label='V2 candidate',color='#238b62')
    ax.set(xticks=x,xticklabels=scores.inputs,ylim=(0,100),ylabel='Held-out-round accuracy (%)',
           title='Seven subjects, 168 word trials: retrospective comparison')
    ax.axhline(12.5,color='#555',ls=':',lw=1,label='Chance (12.5%)')
    ax.spines[['top','right']].set_visible(False);ax.legend();fig.tight_layout()
    fig.savefig(HERE/'figures/accuracy_comparison.png',dpi=160);plt.close(fig)
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'))
    audit=pd.read_csv(HERE/'baseline_v1/recording_audit.csv')
    for subject,word in [('P002','STOP'),('P004','BATHROOM'),('P003','MORE')]:
        data=subjects[subject];trial=next(t for t in data['trials'] if t['round']==1 and t['word']==word)
        record=audit[audit.subject_folder==subject].iloc[0].recording
        df=pd.read_csv(ROOT/'word_rounds_data_new/word_rounds_data'/record/'samples.csv',low_memory=False)
        window=next(r for r in data['meta']['ranges'] if r.get('phase')=='word' and r['round']==1 and r['word']==word)
        a=df[(df.source_time_s>=window['start_source_s'])&(df.source_time_s<window['end_source_s'])]
        tx=a.source_time_s.to_numpy()-window['start_source_s'];target=a.target.to_numpy(float)
        fig,axes=plt.subplots(4,1,sharex=True,figsize=(11,8))
        for ax in axes:
            ax.fill_between(tx,0,.85*target/(np.nanmax(target)+1e-8),transform=ax.get_xaxis_transform(),color='gray',alpha=.17,linewidth=0)
            ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
        axes[0].plot(tx,a.emg,lw=.5,color='#8056a5')
        axes[1].plot(trial['time'],trial['banks']['rms20_100'],lw=.9,color='#b06a27')
        axes[2].plot(trial['time'],trial['banks']['median_abs_25'],lw=1,color='#238b62')
        axes[3].plot(tx,a.spiro_signal,lw=.9,color='#2878b5')
        for ax,label in zip(axes,['Raw EMG (ADC)','100 ms RMS (ADC)','V2 robust envelope\n(ADC)','Spirometer (ADC)']):ax.set_ylabel(label)
        axes[-1].set_xlabel('Seconds within the known word window')
        fig.suptitle(f'{subject}, round 1, {word}: gray = recorded template at relative height')
        fig.tight_layout();fig.savefig(HERE/'figures'/f'{subject}_{word}_v1_v2.png',dpi=130);plt.close(fig)
    # Fixed families and stricter automatic procedures are retained, including failures.
    initial=pd.read_csv(HERE/'v2_predictions_initial.csv')
    pooled=pd.read_csv(HERE/'pooled_predictions.csv')
    ablation=[['V1: nested candidate selection','EMG','42/168 (25.0%)'],
              ['Broad V2 within-subject nested search','EMG','29/168 (17.3%)'],
              ['Broad V2 pipeline selected on other people','EMG','28/168 (16.7%)'],
              ['Three-size / three-duration semantic classifier','EMG','Best fixed exploratory candidate: 39/168 (23.2%)'],
              ['Pooled template-code learning, nested round selection','EMG','37/168 (22.0%)'],
              ['Robust median envelope multiscale ridge ensemble (saved V2)','EMG','53/168 (31.5%)'],
              ['Single best robust-envelope candidate (post hoc)','EMG','55/168 (32.7%)'],
              ['Single best fixed-sample-entropy candidate (post hoc)','EMG','55/168 (32.7%)'],
              ['Timing-preserving L1 waveform matcher (saved V2)','Belt','106/168 (63.1%)'],
              ['Training-only selection of small timing warp and EMG weight','Combined','100/168 (59.5%)']]
    report=f'''# V2 signal-processing and word-classification research

## Result and status

The saved V2 candidate improves the retrospective aggregate scores. The largest change is replacing the original feature-concatenation fusion with a training-selected weighted combination. EMG improves substantially for P002 and P004, but the gain is not uniform across people.

{overall}

{subject_table}

These predictions hold out entire rounds, never fit a classifier to the word trial it predicts, and do not take the trial's target waveform, actual word or template ID as an inference input. However, preprocessing families were developed by inspecting and repeatedly testing these same seven people. These are **retrospective development results, not an untouched confirmation set**. The two fixed V2 components are engineering candidates chosen after exploration; their apparent gains may be optimistic. Collecting new recordings is the next validation step.

The combined model's radius and EMG weight are chosen using only the two outer-training rounds; ties favor less EMG. The full-recording fitted model files use all 24 trials to prepare future inference and are not used to calculate the held-out scores above.

## What the actual signals show

- P002 and P004 have large, nearly periodic sharp deflections that dominate conventional RMS. Their regularity and shape are consistent with cardiac contamination, but no separate ECG reference was recorded, so this is an interpretation rather than a confirmed ECG diagnosis.
- P003's raw EMG spans only a small ADC range and has little visible three-breath modulation. Its belt is also nearly flat for many instructed breaths. Filtering cannot recover a reliable three-breath code when the recorded channel does not contain one.
- P005 and P006 show more tonic/slowly changing activity than clean repetitions of the intended three pulses. P007 has a large amplitude-state change within round 1. P008 has substantial belt upper-range exposure (already documented in V1).
- Your area/peak/width/pause hypothesis was tested explicitly. Features included burst area fractions, peak height, width at 50% and 80% prominence, onset/offset, gaps, activity center, rise/fall rate and height/area ratios. A hierarchical model also classified three intended depth categories and three intended length categories before matching each subject's known word codebook.
- The semantic approach did not beat the saved V1 EMG score: its best fixed exploratory candidate achieved 39/168. In template-aligned diagnostic crops, intended depth vs gated-EMG peak had subjectwise Spearman correlations from about -0.13 to +0.32, mostly near zero. Those template-aligned crops are **diagnostics only** and never enter the word classifier.
- EMG area under the envelope is an activity-time measure. It is not a measured volume of air. Intended small/medium/large depth also need not equal small/medium/large EMG in a noisy surface recording.

## Saved V2 processing

### EMG

1. Causal fourth-order 20-450 Hz Butterworth band-pass on each observed EMG word window.
2. Form approximately 20 ms blocks. Convert each block's median absolute amplitude to a Gaussian-equivalent amplitude estimate by dividing by 0.6745.
3. Median-smooth at approximately 260, 500 and 1020 ms; lightly Gaussian-smooth at about 60 ms. Median smoothing suppresses brief extreme peaks more strongly than squared-amplitude RMS.
4. Retain 32 normalized shape points and a small set of magnitude/area-distribution statistics for each envelope.
5. Fit three ridge classifiers (alpha=10), standardizing features with training data only. Standardize their class scores and average across the three time scales.

This is a robust-envelope classifier, not a claim that true respiratory EMG has been fully separated from ECG. Conventional RMS, ARV, high-pass cutoffs of 20/40/80 Hz, 60 Hz harmonic notches, low-frequency motion, simple QRS gating, single-channel cardiac-template subtraction, multiband activity and fixed sample entropy were also tested. Their manifests and outcomes, including failures, are retained.

### Belt

The original causal belt filters and two classifier channels are retained (drift-corrected belt and smoothed derivative). Each word is normalized and represented by the original 32 points, then interpolated to 96 comparison points. Instead of a high-dimensional concatenation classifier, V2 uses mean absolute waveform distance to the training examples of each class. The default matcher permits no time warping, preserving discriminative gaps. The fusion procedure may select a one-point warp (about one percent of the window) using training rounds.

### Fusion

EMG and belt class scores are normalized separately and combined with weights from 0, 0.1, 0.25, 0.5, 0.75 or 1 for EMG. The weight and small belt warp are selected in an inner training-only round split. A zero EMG weight is allowed when the extra channel does not help training validation. The combined candidate still trails the fixed belt matcher overall; use the fixed belt default when maximizing the present aggregate score is the priority.

## Ablations and unsuccessful approaches

{table(['Procedure','Inputs','Outcome'],ablation)}

The broad initial search contained 508 feature/model candidates, a later artifact/envelope bank 217, fixed sample entropy 120, constrained matching 65, semantic models 36, and pooled learning 348. Each bank's options were written before running that bank. This is a large retrospective exploration for 168 trials, and test-score maxima must not be read as independent proof. Broad within-subject tuning often performed worse because each inner split has only one example per word for training.

## Uncertainty

Subject-cluster bootstrap intervals for the V2-minus-V1 gain were approximately: EMG -3.6 to +19.0 percentage points; belt -1.2 to +17.9; combined +8.9 to +35.7. These describe variation across the seven recorded people, do not correct for the model search, and should not be used as confirmatory significance claims. EMG improved in four subjects and worsened in three. A separate new recording set is needed to establish the magnitude of improvement.

## Literature used

1. [ReSurfEMG: A Python Package for Comprehensive Analysis of Respiratory Surface EMG (2025)](https://www.mdpi.com/1424-8220/25/20/6465). This original software/methodology study shows that filtering changes envelope duration, peak and electrical time product, and describes artifact removal and fixed sample entropy. It motivated testing robust envelopes and explicitly checking their timing effects.
2. [Surface EMG-based quantification of inspiratory effort: a quantitative comparison with Pes (2021)](https://link.springer.com/article/10.1186/s13054-021-03833-w). This original study used EMG-time products to estimate inspiratory effort, with substantial between-person variation in conversion. It supports investigating area while avoiding an interpretation as airflow volume.
3. [Advanced waveform analysis of diaphragm surface EMG (2024)](https://link.springer.com/article/10.1186/S13054-024-04978-0). This original study used ECG-reference gating, 200 ms RMS, baseline and signal-quality checks; many low-quality waveforms were excluded. Here no subject/trial was removed to improve the V2 score, and we did not claim ECG-reference cleaning because our dataset has no reference ECG.

## Version preservation and reproducibility

- `baseline_v1/`: frozen original source, audit, results and 21 V1 model artifacts.
- `models_v2/`: seven fitted V2 subject models plus fixed belt defaults and a selection manifest.
- `model_v2.py`: readable inference API. `predict` accepts only measured belt/EMG feature arrays; it does not accept the true word or template.
- `inspect_v2.ipynb`: Matplotlib widget notebook for the selected subject/word, raw signals, envelopes and model points.
- `prepare_signals.py`, `additional_signals.py`, `search_models.py`, `semantic_models.py`, `pooled_models.py`, `entropy_envelopes.py`, `search_entropy.py`, `elastic_models.py`, `evaluate_fusion.py`: complete research stages. Run the preparation and initial search before later stages as described in README.md.
- `v2_final_predictions.csv`: every held-out prediction from the saved V2 procedures.
- `comparison_summary.csv`, `paired_comparison.csv`: direct matched comparisons.
- `data_hashes.json`: input recordings fixed by SHA-256. All seven hashes matched V1.
- Saved inference was reloaded successfully. Raw-data extraction reproduced cached training/evaluation features to 1e-9 for the first and last word in every round of every subject (42 checks).

Source recordings, the production data-collection app and the existing subject notebook were not modified. The bundle omits raw-signal caches; they can be regenerated from the existing local recordings.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8')
    readme='''# Reproduce V2 research

Keep this directory at `breathcomm_app/experiments/emg_improvement_v2/`, with the original project code and `word_rounds_data_new/word_rounds_data/` available. Use the existing Anaconda Python environment (numpy, pandas, scipy, scikit-learn, matplotlib, numba, joblib, nbformat; ipympl for notebook widgets).

Run in this order:

1. `python prepare_signals.py`
2. `python search_models.py`
3. `python semantic_models.py`
4. `python pooled_models.py`
5. `python additional_signals.py`
6. `python search_additional.py`
7. `python entropy_envelopes.py`
8. `python search_entropy.py`
9. `python elastic_models.py`
10. `python evaluate_fusion.py`
11. `python model_v2.py`

Steps 3, 4, 7 and 8 are research ablations, not required for V2 inference. Cached signals are local intermediate data and intentionally omitted from the downloadable archive. `baseline_v1` Python files are source snapshots, not standalone entry points at their archived locations.

For new predictions, import `WordModelV2` from `model_v2.py`, load the appropriate `models_v2/<subject>.joblib`, call `extract_window` on the measured round and known word window, and pass the returned arrays to the model's `predict`. The `belt_default` model is the fixed belt matcher; `model` includes training-selected fusion. Models were fitted on all 24 available trials for future inference, so replay on those same trials is not an independent accuracy test.

Read RESULTS.md before interpreting the gains. V2 is a retrospective research candidate. V1 remains preserved and the acquisition app was not changed.
'''
    (HERE/'README.md').write_text(readme,encoding='utf-8')
    sources={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.rglob('*.py') if '__pycache__' not in p.parts}
    manifest=dict(version='V2 research candidate',baseline='V1 frozen 2026-11-03 seven-recording evaluation',
        status='Retrospective development; new recordings required for confirmation',
        metrics=scores.to_dict('records'),source_sha256=sources,
        default_recommendation='Fixed timing-preserving belt matcher; EMG/fusion remain optional research outputs',
        production_changed=False)
    (HERE/'version_manifest.json').write_text(json.dumps(manifest,indent=2))
    (ROOT/'MODEL_VERSIONS.md').write_text('''# BreathComm classification versions

V1 is preserved at `experiments/emg_improvement_v2/baseline_v1/`. Its seven-new-recording scores are EMG 25.0%, belt 54.8%, and concatenated belt+EMG 36.9% (168 trials).

V2 research candidate is at `experiments/emg_improvement_v2/`. Its retrospective held-out-round scores are robust EMG ensemble 31.5%, timing-preserving belt matcher 63.1%, and training-selected late fusion 59.5%. It improves some subjects strongly and worsens others. These seven recordings were used for development; fresh recordings are required to confirm gains.

The fixed belt matcher is the preferred V2 default by present aggregate accuracy. The old acquisition app and subject notebook remain unchanged. See RESULTS.md and version_manifest.json for model settings, limitations, exact predictions, input/source hashes and saved models. Do not discard V1 or present V2 as independently confirmed.
''',encoding='utf-8')
    print(overall,flush=True)


if __name__=='__main__':run()
