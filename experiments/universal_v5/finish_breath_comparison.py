"""Report completed breath evaluation and nested selection across model families."""
from pathlib import Path
import json,zipfile
import numpy as np,pandas as pd,joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from processing import read_recording
import breath

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run():
    pattern=pd.read_csv(HERE/'results/predictions.csv');pattern=pattern[pattern['mode'].isin(['belt','emg','combined'])]
    structured=pd.read_csv(HERE/'results/structured_predictions.csv')
    ps=json.loads((HERE/'results/selection.json').read_text());ss=json.loads((HERE/'results/structured_selection.json').read_text());out=[];decisions=[]
    for a,b in zip(ps,ss,strict=True):
        key=(a['protocol'],str(a['held_out']),a['mode']);assert key==(b['protocol'],str(b['held_out']),b['mode'])
        family='structured' if b['inner_accuracy']>a['inner_accuracy'] else 'pattern';source=structured if family=='structured' else pattern
        q=source[(source.protocol==key[0])&(source.held_out.astype(str)==key[1])&(source['mode']==key[2])].copy();q['family']=family
        out.append(q);decisions.append(dict(protocol=key[0],held_out=key[1],mode=key[2],family=family,pattern_inner_accuracy=a['inner_accuracy'],structured_inner_accuracy=b['inner_accuracy']))
    final=pd.concat(out,ignore_index=True)
    # Preserve the previous pattern-only results and deployment choices.
    for name in ['final_predictions.csv','final_accuracy.csv','final_accuracy_by_subject.csv']:
        old=HERE/'results'/name;backup=old.with_name('pattern_only_'+name)
        if old.exists() and not backup.exists():backup.write_bytes(old.read_bytes())
    final.to_csv(HERE/'results/final_predictions.csv',index=False)
    for groups,name in [(['protocol','mode'],'final_accuracy.csv'),(['protocol','mode','subject'],'final_accuracy_by_subject.csv')]:
        q=final.groupby(groups).correct.agg(['sum','size']);q['accuracy_percent']=q['sum']/q['size']*100;q.to_csv(HERE/'results'/name)
    (HERE/'results/family_selection.json').write_text(json.dumps(decisions,indent=2))
    deployment=[];pc=pd.read_csv(HERE/'results/candidates.csv');sc=pd.read_csv(HERE/'results/structured_candidates.csv')
    for mode in ['belt','emg','combined']:
        def maximum(frame,keys):
            s=frame[(frame.protocol=='unseen_subject')&(frame['mode']==mode)].groupby(keys)[['correct','n']].sum();return float((s.correct/s.n).max())
        pa=maximum(pc,['representation','kind']);sa=maximum(sc,['kind','weight']);family='structured' if sa>pa else 'pattern'
        deployment.append(dict(mode=mode,family=family,file=f'{"structured" if family=="structured" else "universal"}_{mode}.joblib',selection_accuracy_not_independent_test=max(pa,sa),requires_configured_calibration_timings=family=='structured'))
    (HERE/'models/deployment.json').write_text(json.dumps(deployment,indent=2))
    for frame in [pattern,structured,final]:
        for protocol in ['unseen_subject','pooled_held_round']:
            for mode in ['belt','emg','combined']:
                q=frame[(frame.protocol==protocol)&(frame['mode']==mode)];assert len(q)==144;assert q[['subject','round','position']].drop_duplicates().shape[0]==144;assert 'P003' not in set(q.subject)
    data=read_recording(next((ROOT/'word_rounds_data_new/word_rounds_data/P002').glob('session_*')))
    from structured import prepare,StructuredModel
    checks=[]
    # Verify optimized decoder exactly agrees with the original mathematical decoder.
    rows=data['rows'];prepared=[prepare(r,'belt',data['codebook']) for r in rows];indices=np.arange(8,24)
    for kind in ['logistic_regularized','trees']:
        m=StructuredModel().fit(prepared,rows,indices,kind,0.)
        for weight in [0.,.5,2.,8.]:
            m.weight=weight
            for p in prepared[:8]:assert m.predict_prepared(p)==breath.decode(m.model,p['events'],p['X'],p['book'],weight)[0]
    for d in deployment:
        m=joblib.load(HERE/'models'/d['file']);s=data['rows'][0]['signal'];changed=dict(s,word='INVALID',template={'actual':'INVALID'});mapping={w:t['template_id'] for w,t in data['codebook'].items()}
        if d['family']=='pattern':assert m.predict(s,mapping)==m.predict(changed,mapping)
        else:assert m.predict(s,data['codebook'],d['mode'])==m.predict(changed,data['codebook'],d['mode'])
        checks.append(dict(mode=d['mode'],reloaded=True,actual_metadata_ignored=True))
    (HERE/'breath_verification.json').write_text(json.dumps(dict(optimized_decoder_reference_matches=64,complete_predictions_checked=True,P003_excluded=True,deployment_checks=checks),indent=2))
    table='| Method | Input | Unseen subjects | Known people, held-out rounds |\n| --- | --- | ---: | ---: |\n'
    for family,frame in [('Pattern V5',pattern),('Breath decoder',structured),('Training-selected family',final)]:
        for mode in ['belt','emg','combined']:
            values=[]
            for protocol in ['unseen_subject','pooled_held_round']:
                q=frame[(frame.protocol==protocol)&(frame['mode']==mode)];values.append(f'{100*q.correct.mean():.1f}% ({int(q.correct.sum())}/144)')
            table+=f'| {family} | {mode} | {values[0]} | {values[1]} |\n'
    by=structured[structured.protocol=='unseen_subject'].groupby(['subject','mode']).correct.sum().unstack()
    per='| Subject | Belt | EMG | Combined |\n| --- | ---: | ---: | ---: |\n'
    for subject,row in by.iterrows():per+=f'| {subject} | {row.belt}/24 ({row.belt/24*100:.1f}%) | {row.emg}/24 ({row.emg/24*100:.1f}%) | {row.combined}/24 ({row.combined/24*100:.1f}%) |\n'
    report='''# Universal V5.1: completed shared individual-breath comparison

P003 remains collected, retained and excluded under analysis_cohort.json because 93.3% of belt word samples stayed near the lower floor (250-290 counts, centered near 270). Six other subjects, 144 trials, remain included. Earlier pattern-only V5 results are preserved separately.

'''+table+'''
## Per-subject breath decoder, entirely held-out person

'''+per+'''
## How the model transfers

The shared decoder detects candidate breaths from the measured belt/EMG signal, classifies each breath's depth and duration, and combines those probabilities with observed gaps/onset/peak intervals to score all eight word codes. Per-window normalization reduces gain and absolute-duration differences. Training labels are weak labels aligned with intended templates, not manually verified breath labels. Logistic versus ExtraTrees and four timing weights are selected using training people only.

Leave-one-subject-out evaluation trains on five people and tests the sixth, repeated six times. Inner leave-person-out validation selects settings. Pooled held-round evaluation trains a shared model on two rounds from every included subject and tests the other round. Both have 144 held-out predictions per input. Family selection compares the best INNER validation score of each family, never its outer test accuracy. This matters: picking the highest final test result is retrospective model development and does not independently confirm a gain.

## Configuration and deployment limits

No labeled trials from the held-out person train these models. However, the breath decoder is NOT a zero-calibration factory model: all eight candidate templates for the held-out person are provided as configuration. Their timings were originally generated from that person's spirometer baseline calibration. The actual test word and its single correct template are never given to inference. The earlier pattern-ID classifier uses only the configured word-to-pattern mapping and needs no baseline timing calibration. Random word assignments differ across subjects, so direct word pooling is inconsistent.

Evaluation uses presegmented full word windows, not continuous live onset detection. Offline whole-window smoothing and normalization require the completed window. Spirometer waveforms are not classifier inputs, but structured codebooks carry an indirect calibration dependency. Six existing research subjects are a small development cohort; fresh people with a fixed codebook and prospectively defined calibration policy are needed to establish product performance.

Saved models are refit on all 144 trials after evaluation. Do not score their training recordings as evidence of new-person accuracy. models/deployment.json records a full-data selection for later research inference; its selection score is not independent confirmation. The acquisition app and V1-V4 remain unchanged.

## Completion and verification

The interrupted comparison completed locally with an active Python network guard after source inspection and a successful network-block test. No prior rejected network destination was contacted by evaluator code. Optimized decoding was checked against the original decoder on 64 predictions. All per-mode outer results contain each of the 144 trials once; subject isolation is asserted. Saved shared models reload and ignore injected actual-word/template metadata.

Run evaluate.py, evaluate_structured.py, finish_breath_comparison.py in that order to reproduce. The model inference CLI and notebook now use the training-selected deployment/results. Read RESULTS_pattern_only.md for the preserved prior report. Raw data are retained in the original project, not included in the archive.
'''
    report_path=HERE/'RESULTS.md';backup=HERE/'RESULTS_pattern_only.md'
    if not backup.exists():backup.write_bytes(report_path.read_bytes())
    report_path.write_text(report,encoding='utf-8');(HERE/'BREATH_RESULTS.md').write_text(report,encoding='utf-8')
    (HERE/'README.md').write_text('# Universal V5.1\n\nThe shared breath comparison is complete. See RESULTS.md for nested unseen-subject/held-round accuracy and calibration limitations. Previous V5 pattern-only results are preserved. Use inspect_results.ipynb for interactive held-out results.\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True);x=np.arange(3)
    for ax,protocol,title in zip(axes,['unseen_subject','pooled_held_round'],['Entirely unseen subjects','Known subjects, held-out rounds']):
        for j,(label,frame) in enumerate([('Pattern V5',pattern),('Breath decoder',structured),('Selected family',final)]):
            ax.bar(x+(j-1)*.25,[100*frame[(frame.protocol==protocol)&(frame['mode']==m)].correct.mean() for m in ['belt','emg','combined']],.25,label=label)
        ax.set(xticks=x,xticklabels=['Belt','EMG','Combined'],ylim=(0,100),title=title);ax.axhline(12.5,color='gray',ls=':')
    axes[0].set_ylabel('Word accuracy (%)');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(HERE/'results/breath_comparison.png',dpi=160);plt.close(fig)
    version_path=ROOT/'MODEL_VERSIONS.md';text=version_path.read_text(encoding='utf-8')
    if '## Universal V5.1' not in text:
        text+='\n\n## Universal V5.1\n\nShared individual-breath comparison completed with network guard. See experiments/universal_v5/BREATH_RESULTS.md for nested results and configured calibration timing dependency. Pattern-only V5 preserved in RESULTS_pattern_only.md. Training-selected family results are not the same as choosing the best outer test family. P003 remains excluded and retained.\n';version_path.write_text(text,encoding='utf-8')
    archive=ROOT/'universal_v5_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT/'analysis_cohort.json','analysis_cohort.json')
        for path in sorted(HERE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:z.write(path,Path('universal_v5')/path.relative_to(HERE))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(table);print(per);print('Package',archive.stat().st_size,'bytes')

if __name__=='__main__':run()
