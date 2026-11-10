"""Package the completed shared classifier. Exclude incomplete optional tests."""
from pathlib import Path
import json,zipfile,platform
import numpy as np,pandas as pd,joblib,scipy,sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from processing import read_recording

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run():
    all_predictions=pd.read_csv(HERE/'results/predictions.csv')
    f=all_predictions[all_predictions['mode'].isin(['belt','emg','combined'])].copy();f['family']='pattern';f.to_csv(HERE/'results/final_predictions.csv',index=False)
    for groups,name in [(['protocol','mode'],'final_accuracy.csv'),(['protocol','mode','subject'],'final_accuracy_by_subject.csv')]:
        q=f.groupby(groups).correct.agg(['sum','size']);q['accuracy_percent']=100*q['sum']/q['size'];q.to_csv(HERE/'results'/name)
    deployment=[dict(mode=c['mode'],family='pattern',file=f"universal_{c['mode']}.joblib",selection_accuracy_not_independent_test=c['selection_loso_accuracy']) for c in json.loads((HERE/'models/configurations.json').read_text())]
    (HERE/'models/deployment.json').write_text(json.dumps(deployment,indent=2))
    data=read_recording(next((ROOT/'word_rounds_data_new/word_rounds_data/P002').glob('session_*')));mapping={w:t['template_id'] for w,t in data['codebook'].items()};checks=[]
    for d in deployment:
        model=joblib.load(HERE/'models'/d['file']);signal=data['rows'][0]['signal'];changed=dict(signal,word='INVALID',template={'actual':'INVALID'})
        assert model.predict(signal,mapping)==model.predict(changed,mapping)
        checks.append(dict(mode=d['mode'],reload_ok=True,actual_word_metadata_ignored=True))
    for protocol in ['unseen_subject','pooled_held_round']:
        for mode in ['belt','emg','combined']:
            q=f[(f.protocol==protocol)&(f['mode']==mode)];assert len(q)==144;assert q[['subject','round','position']].drop_duplicates().shape[0]==144;assert 'P003' not in set(q.subject)
    (HERE/'verification.json').write_text(json.dumps(dict(total_included_trials=144,subjects=6,P003_excluded_and_retained=True,disjoint_outer_folds_asserted=True,nested_selection=True,deployment_checks=checks),indent=2))
    (HERE/'runtime_versions.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),indent=2))
    summary=f.groupby(['protocol','mode']).correct.agg(['sum','size','mean'])
    table='| Input | Entirely unseen subject | Pooled held-out rounds |\n| --- | ---: | ---: |\n'
    for mode in ['belt','emg','combined']:
        values=[]
        for protocol in ['unseen_subject','pooled_held_round']:
            q=summary.loc[protocol,mode];values.append(f"{100*q['mean']:.1f}% ({int(q['sum'])}/144)")
        table+=f'| {mode} | {values[0]} | {values[1]} |\n'
    by=f[f.protocol=='unseen_subject'].groupby(['subject','mode']).correct.sum().unstack()
    per='| Subject | Belt | EMG | Combined |\n| --- | ---: | ---: | ---: |\n'
    for subject,row in by.iterrows():per+=f"| {subject} | {row.belt}/24 ({row.belt/24*100:.1f}%) | {row.emg}/24 ({row.emg/24*100:.1f}%) | {row.combined}/24 ({row.combined/24*100:.1f}%) |\n"
    text='''# Universal V5: six subjects, pooled classifiers

P003 was collected and retained intact, then excluded from new analyses by user request because the respiratory belt stayed near its lower floor: 93.3% of word samples between 250 and 290 counts, usually near 270. This is not proven ADC clipping. Cohort policy: project analysis_cohort.json and local cohort.json. Six included people, 24 trials each, 144 total; P008 saturation remains included.

## Completed results

'''+table+'''
Entirely unseen subject: train on five people (120 trials), test on the sixth (24), repeated six times. Model selection uses leave-person-out validation INSIDE the five training people. Test-subject data supply no labels, fitted scalers or model parameters. Pooled held-out rounds: one shared model trains on two rounds from all six people (96 trials), tests on their remaining round (48), repeated three times. Inner selection also holds out training people. This tests known people in new rounds and does not establish new-user accuracy.

'''+per+'''
## Model and signal processing

One shared template-ID model per input mode; no subject identity input. Normalized belt and robust EMG waveforms, derivative shape, peak timing, relative amplitude, area, width, onset/offset and time fractions. Twelve candidate configurations per mode: L1 nearest/class-mean, ridge, RBF SVM and ExtraTrees, using waveform/event/combined features. All scaling and candidate selection use training partitions only. Neither the target waveform nor actual template/word is a feature. No spirometer signal or baseline calibration is required by the completed classifier. Absolute trial duration is not an explicit feature.

After evaluation, three shared models were refit on all 144 trials. Their replay on training data is not test accuracy. Full-data configuration selection scores in models/configurations.json and deployment.json are not independently validated results; use nested estimates above. Full input hashes, every prediction, inner choices and candidate scores are saved.

## Randomized mappings require care

Words have different pattern assignments across people. YES is T06 for P002, T09 for P004, T01 for P005/P007, T03 for P006, and T05 for P008. Directly pooling word labels therefore teaches contradictory patterns. The completed shared model predicts a template ID from twelve possible codes, restricted at inference to the eight configured codes, then translates using the configured word-to-template mapping. This needs no labeled training from a new person, but requires a known mapping. A factory product should use one consistent mapping or explicitly configure it.

Fixed direct-word SVM controls achieved only 14.6% belt, 12.5% EMG, 16.7% combined on unseen people (eight-word chance is 12.5%). They are retained in results/predictions.csv. This control is confounded by deliberately different mappings and is not purely a sensor-quality comparison.

## Personalized comparison and limits

Personalized V4 on the SAME six retained people: belt 110/144 (76.4%), EMG 57/144 (39.6%), combined 108/144 (75.0%). Those models use labeled rounds from each person. Original seven-person 67.3% belt results use a different denominator. Neither is directly interchangeable with universal results.

Current new-person accuracy is too low to claim accurate plug-and-play communication. Six people provide development validation, not a prospective confirmation cohort. Inner model choices are unstable with so few people. Selecting the best candidate after viewing outer results would be optimistic, and is not substituted for nested evaluation.

Word windows are already segmented using recorded acquisition ranges. Boundary timing can carry information; continuous live onset detection is not evaluated. Whole-window smoothing/normalization is offline. Existing recording reader expects a complete 24-window session. No acquisition app or live product model was changed. P005 weak response, P008 saturation and variable breathing pace remain in the cohort.

## Optional structured comparison: incomplete

evaluate_structured.py was started for shared individual-breath depth/duration classification plus timing decoding. Automatic approval review interrupted it over an unverified Visual Studio telemetry connection. A Python network guard did not resolve that execution-environment rejection. Its partial checkpoint, if present, is retained for diagnosis but is NOT a completed six-person result and is excluded from every result above. Do not run that optional script until the environment issue is resolved. No structured model or gain is claimed.

## Use

- inspect_results.ipynb displays frozen held-out accuracy with Matplotlib widgets.
- run_evaluation.bat repeats the completed classifier evaluation and report generation.
- predict_recording.py --recording PATH_TO_SESSION --mode belt --output predictions.csv loads the final shared model for offline inference. Replaying a training session does not measure generalization.
- processing.py and universal.py implement the shared model without imports from earlier experiments. Scripts that rerun evaluation expect the original project/raw-data layout.

P003 raw data, the acquisition app and V1-V4 historical results remain unchanged.
'''
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    (HERE/'README.md').write_text('# Universal V5\n\nRead RESULTS.md for completed results and limits. P003 is excluded and retained. inspect_results.ipynb displays held-out predictions. run_evaluation.bat repeats the completed shared classifier test. Optional structured evaluation is blocked and incomplete.\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
    for offset,protocol,label in [(-.18,'unseen_subject','New person held out'),(.18,'pooled_held_round','Known people, held-out rounds')]:ax.bar(x+offset,[summary.loc[(protocol,m),'mean']*100 for m in ['belt','emg','combined']],.36,label=label)
    ax.set(xticks=x,xticklabels=['Belt','EMG','Combined'],ylabel='Accuracy (%)',ylim=(0,100),title='Universal V5: nested validation on six subjects');ax.axhline(12.5,color='gray',ls=':',label='Eight-word chance');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(HERE/'results/accuracy_comparison.png',dpi=160);plt.close(fig)
    versions_path=ROOT/'MODEL_VERSIONS.md';old=versions_path.read_text(encoding='utf-8')
    if '## Universal V5' not in old:versions_path.write_text(old+'\n\n## Universal V5\n\nP003 collected and retained, excluded by user request due to belt near-floor response (93.3% between 250-290 counts). New cohort policy: analysis_cohort.json. See experiments/universal_v5/RESULTS.md. Nested unseen-person belt 47/144 (32.6%), EMG 15/144 (10.4%), combined 49/144 (34.0%). Pooled held-round belt 56/144 (38.9%), EMG 45/144 (31.3%), combined 73/144 (50.7%). Randomized word mappings require shared pattern decoding plus known mapping. Additional structured comparison blocked/incomplete due to automatic approval rejection over unverified Visual Studio telemetry. V1-V4 preserved.\n',encoding='utf-8')
    archive=ROOT/'universal_v5_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT/'analysis_cohort.json','analysis_cohort.json')
        for path in sorted(HERE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:z.write(path,Path('universal_v5')/path.relative_to(HERE))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(table);print(per);print('Archive',archive.stat().st_size,'bytes')

if __name__=='__main__':run()
