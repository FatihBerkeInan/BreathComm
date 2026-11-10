"""Create the versioned report and portable archive from completed evaluation."""
from pathlib import Path
import json,hashlib,zipfile,platform,importlib.metadata
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def run():
    frame=pd.read_csv(HERE/'results/predictions.csv')
    assert len(frame)==1008
    assert not frame.duplicated(['subject','procedure','round','position']).any()
    summary=frame.groupby('procedure').correct.agg(['sum','size'])
    labels=['Belt','EMG','Combined'];keys=['belt','emg','combined'];comparison=[]
    for name,key in zip(labels,keys):
        a=summary.loc['stable_'+key];b=summary.loc['adaptive_'+key]
        comparison.append([name,f'{100*a["sum"]/a["size"]:.1f}% ({a["sum"]}/168)',
            f'{100*b["sum"]/b["size"]:.1f}% ({b["sum"]}/168)',f'{int(b["sum"]-a["sum"]):+d} words'])
    overall=table(['Mode','Previously saved pipeline','Unified adaptive candidate','Change'],comparison)
    per_subject=[]
    for subject in frame.subject.unique():
        g=frame[frame.subject==subject]
        per_subject.append([subject,*[f'{100*g[g.procedure=="adaptive_"+key].correct.mean():.1f}%' for key in keys]])
    selected=json.loads((HERE/'results/training_selection.json').read_text())
    without_emg=0
    for row in selected:
        c=row['config'];name,w=c['adaptive_combined_recipe']
        active=name in ['belt_emg','belt_joint_breath','joint_emg'] or (name=='joint_breath' and c['combined_breath_weight']>0)
        without_emg+=not active
    report=f'''# Unified V4: one processing, training and inference system

## Result

The package successfully reproduces the previously saved pipelines. Combining extra evidence through training-selected recipes yields a modest EMG gain and a very small combined-mode gain. Packaging itself does not change accuracy. Belt remains the strongest mode on these recordings.

{overall}

{table(['Subject','Adaptive belt','Adaptive EMG','Adaptive combined'],per_subject)}

All scores use the same seven subjects and 168 word presentations, including saturation-affected recordings. For each person, one entire round is held out, the other two rounds supply training, and component choices/weights use only inner training-round evaluations. This is **within-person, retrospective development**, not unseen-person generalization or independent confirmation. These same seven recordings were used in earlier method development, so the measured gains can be optimistic.

## What was combined

- One shared raw CSV reader and signal-processing path; no runtime imports from V1/V2/V3 experiment directories.
- Original causal belt low-pass/high-pass and smoothed derivative, normalized shape representation and timing-preserving absolute-distance matching.
- Robust EMG envelopes at three smoothing scales with training-standardized ridge classifiers.
- A constrained, derivative-aware EMG waveform matcher added as an optional second EMG view. Training validation chooses its contribution, including zero.
- Supervised individual-breath depth/duration probabilities plus calibrated gap/onset/peak interval likelihoods, evaluated against all eight known word definitions.
- Joint belt/EMG breath features as an optional additional code decoder.
- A compact list of twelve candidate combined recipes. Selection can use a belt hybrid, joint breath evidence, EMG evidence or restrained mixtures. It does not blindly concatenate all features.
- Upper-plateau and lower-floor quality flags. These are reported, do not modify samples, and do not silently exclude any trial.

`stable` reproduces the previously saved best pipelines: belt V3 hybrid, EMG V2 robust ensemble, and combined V3 joint-breath hybrid. All 168 predictions in each of those modes were checked against their original files and matched exactly. `adaptive` is the new candidate and the package default. Both strategies remain available for comparison.

In combined mode, training validation chose a recipe that effectively ignores EMG in {without_emg} of 21 subject/round folds. Therefore, having both sensors available does not imply both must influence every decision. The combined result does not demonstrate that EMG adds useful information beyond the belt: 66.1% is still below belt-only 67.3%.

## Does this make sense?

Yes as a software/research system: preprocessing, quality checks, word vocabulary, fitting, subject models and evaluation now live in one directory with a consistent API. This makes reruns, future recordings and debugging much easier. The measured improvement from further component combination is limited: five extra EMG words and one extra combined word. We should not claim that merely collecting every technique into one model produces a large accuracy gain.

The adaptive EMG gain occurs in P004, P005 and P007; the other four subjects are unchanged relative to the stable EMG ensemble. Combined-mode changes are mixed across people. Fresh recordings are required before treating the new default as a confirmed improvement.

## Running it

The package uses the installed Anaconda Python environment. Keep the directory beside `word_rounds_data_new`, or pass the data location explicitly:

```text
python evaluate.py --data C:/Users/fatih/Desktop/breathcomm_app/word_rounds_data_new/word_rounds_data
```

`run_evaluation.bat` runs that evaluation with the default sibling dataset location and leaves the window open on completion/error. `evaluate.py` regenerates all six comparison outputs and saves seven fitted subject models. The optional `--no-save-models` flag skips final full-data fitting.

For saved-model inference:

```text
python predict_recording.py --model models/P002.joblib --recording PATH_TO_SESSION --mode belt --strategy adaptive --output predictions.csv
```

The mode choices are `belt`, `emg` and `combined`. The strategy choices are `stable` and `adaptive`. Models are subject-specific and tied to that person's known word/template mapping. The input is a complete, pre-segmented recording with known word windows; this package does not perform continuous-stream word-boundary detection. The prediction function receives measured signal features only; actual test word/template labels are not prediction inputs.

The saved models are fitted on all 24 available word presentations for future inference. Replaying them on those same training presentations is not an independent accuracy test; the results in this report come from separate outer-fold fits. Word score softmax values are estimated model outputs, not independently calibrated probabilities.

## Files

- `processing.py`: raw extraction, filters, envelopes, model vectors and quality flags.
- `breath.py`: individual-breath classification and timing/code decoding.
- `system.py`: common fitted components, training-only selection and three-mode prediction API.
- `evaluate.py`: subject-wise held-out-round evaluation and final model fitting.
- `predict_recording.py`: saved-model command-line inference.
- `inspect_system.ipynb`: clean Matplotlib-widget inspection and result tables.
- `models/`: seven fitted subject systems, each supporting all modes and both strategies.
- `results/`: all held-out predictions, overall/per-person metrics, training choices, data hashes and quality flags.
- `verification.json`: reproducibility and input-isolation checks.
- `runtime_versions.json`: exact installed software versions used for this package.

Raw recordings, previous V1/V2/V3 code and the acquisition app were not changed. The archive contains model feature representations but does not contain the raw recordings.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8')
    (HERE/'README.md').write_text('''# Unified V4

Start with RESULTS.md for the measured accuracy and limits. Open inspect_system.ipynb with the Anaconda kernel, or run run_evaluation.bat. Source files are ordinary readable Python. Raw recordings are not included; pass their existing location to evaluate.py. Saved models support belt, emg, and combined modes. The default strategy is adaptive; stable reproduces V2/V3 reference pipelines.

Dependencies: numpy, pandas, scipy, scikit-learn, joblib. Matplotlib, ipympl and nbformat are used for the inspection notebook/report. See runtime_versions.json for the environment used. When loading saved joblib models, use a matching software environment.

The package directory is self-contained for runtime inference and evaluation and does not import earlier experiment directories. Models are specific to the recorded subject and word-template mapping. No live serial acquisition or continuous word segmentation is implemented here.
''',encoding='utf-8')
    versions={'python':platform.python_version()}
    for package in ['numpy','pandas','scipy','scikit-learn','joblib','matplotlib','ipympl','nbformat']:
        versions[package]=importlib.metadata.version(package)
    (HERE/'runtime_versions.json').write_text(json.dumps(versions,indent=2))
    manifest=dict(version='Unified V4 research candidate',default_strategy='adaptive',modes=keys,
        n_subjects=7,n_trials=168,results={key:dict(correct=int(row['sum']),n=int(row['size']),accuracy_percent=100*row['sum']/row['size']) for key,row in summary.iterrows()},
        input_hashes=json.loads((HERE/'results/input_hashes.json').read_text()),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},
        validation_status='Retrospective within-person held-out-round development; fresh-recording confirmation required')
    (HERE/'version_manifest.json').write_text(json.dumps(manifest,indent=2))
    # This record remains visible to future work in the original project.
    project_versions=HERE.parent/'MODEL_VERSIONS.md'
    if project_versions.exists():
        text=project_versions.read_text(encoding='utf-8')
        if '## Unified V4' not in text:
            text+='''\n\n## Unified V4

Self-contained package at `unified_v4/`, supporting belt, EMG and combined modes with one raw-processing path. Stable mode exactly reproduces all 168 predictions per saved V2/V3 reference pipeline. Adaptive candidate: belt 113/168 (67.3%), EMG 58/168 (34.5%), combined 111/168 (66.1%). EMG gains five words and combined gains one relative to stable pipelines. These are retrospective within-person development scores on the same seven recordings; fresh data is required for confirmation. V1/V2/V3 remain unchanged. See unified_v4/RESULTS.md and version_manifest.json.
'''
            project_versions.write_text(text,encoding='utf-8')
    figure,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
    old=[100*summary.loc['stable_'+k,'sum']/168 for k in keys]
    new=[100*summary.loc['adaptive_'+k,'sum']/168 for k in keys]
    ax.bar(x-.18,old,.36,label='Saved pipeline',color='#aab3bf');ax.bar(x+.18,new,.36,label='Unified adaptive',color='#238b62')
    ax.set(xticks=x,xticklabels=labels,ylim=(0,100),ylabel='Held-out-round accuracy (%)',title='Unified V4: modest gains from component selection')
    ax.spines[['top','right']].set_visible(False);ax.legend();figure.tight_layout();figure.savefig(HERE/'results/comparison.png',dpi=150);plt.close(figure)
    archive=HERE.parent/'unified_v4_system.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(HERE.rglob('*')):
            if file.is_file() and '__pycache__' not in file.parts:z.write(file,Path('unified_v4')/file.relative_to(HERE))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(overall,flush=True);print('Archive:',archive,archive.stat().st_size,'bytes',flush=True)


if __name__=='__main__':run()
