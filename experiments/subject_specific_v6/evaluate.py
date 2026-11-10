"""Evaluate one subject per invocation; complete checkpoint, no background service."""
from pathlib import Path
import argparse,json,time,hashlib
import offline_guard
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from baseline import System,Components,mix,WORDS
from methods import SPECS,make,normalize,detect

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def emg_gate(belt,emg,signals):
    a=np.sort(belt,axis=1);b=np.sort(emg,axis=1)
    clean=[]
    for s in signals:
        e=s['banks']['median_abs_25'];span=np.percentile(e,95)-np.percentile(e,10)
        clean.append(span>1e-6)
    gate=.25*(b[:,-1]-b[:,-2]>.8)*(a[:,-1]-a[:,-2]<.5)*np.asarray(clean)
    return (1-gate[:,None])*belt+gate[:,None]*emg


def run(subject):
    start=time.monotonic();cohort=json.loads((ROOT/'analysis_cohort.json').read_text());assert subject in cohort['included_subjects']
    folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'));data=read_recording(folder);rows=data['rows'];book=data['codebook'];labels=np.array([WORDS.index(r['word']) for r in rows]);rounds=np.array([r['round'] for r in rows]);ids=np.arange(24)
    predictions=[];selections=[];audits=[];old=pd.read_csv(ROOT/'unified_v4/results/predictions.csv')
    for row in rows:
        for detector in ['default','adaptive']:
            es=detect(row['signal'],detector);audits.append(dict(subject=subject,round=row['round'],position=row['position'],word=row['word'],detector=detector,candidate_count=len(es),**row['signal']['quality']))
    for held in [1,2,3]:
        train=ids[rounds!=held];test=ids[rounds==held];training=[rows[i] for i in train];signals=[rows[i]['signal'] for i in test]
        baseline=System().fit(training,book);v=baseline.all_scores(signals);base_outer=v['adaptive_belt'];base_combined=v['adaptive_combined'];emg_outer=baseline.model.scores(signals)['E']
        reference=old[(old.subject==subject)&(old.procedure=='adaptive_belt')&(old['round']==held)].sort_values('position').predicted.tolist()
        assert [WORDS[g] for g in base_outer.argmax(1)]==reference,'Baseline parity failure'
        inner_base=[];inner_emg=[];inner_truth=[];inner_signals=[];inner_splits=[]
        for validation in sorted(set(rounds[train])):
            a=train[rounds[train]!=validation];b=train[rounds[train]==validation]
            model=Components().fit([rows[i]['signal'] for i in a],[rows[i]['word'] for i in a],book,baseline.config['breath_specs'])
            s=[rows[i]['signal'] for i in b];values=model.scores(s)
            inner_base.append(mix(values['B'],values['C'],baseline.config['belt_breath_weight'],values['C_valid']));inner_emg.append(values['E']);inner_truth.extend(labels[b]);inner_signals.extend(s);inner_splits.append((a,b))
        inner_base=np.concatenate(inner_base);inner_emg=np.concatenate(inner_emg);truth=np.array(inner_truth)
        validation_scores={'baseline':inner_base};test_scores={'baseline':base_outer,'baseline_combined':base_combined}
        fitted_models={}
        for name in SPECS:
            inner=[]
            for a,b in inner_splits:
                model=make(name).fit([rows[i] for i in a],book);inner.append(model.scores([rows[i]['signal'] for i in b]))
            inner=np.concatenate(inner);model=make(name).fit(training,book);outer=model.scores(signals);fitted_models[name]=model
            validation_scores[name]=inner;test_scores[name]=outer
            for weight in [.25,.5]:
                key=f'baseline_plus_{name}_{weight}';validation_scores[key]=(1-weight)*inner_base+weight*inner;test_scores[key]=(1-weight)*base_outer+weight*outer
        validation_scores['quality_emg']=emg_gate(inner_base,inner_emg,inner_signals);test_scores['quality_emg']=emg_gate(base_outer,emg_outer,signals)
        inner_correct={name:int((values.argmax(1)==truth).sum()) for name,values in validation_scores.items()}
        selected=max(inner_correct,key=inner_correct.get);baseline_n=inner_correct['baseline'];conservative=selected if inner_correct[selected]>=baseline_n+2 else 'baseline'
        test_scores['selected']=test_scores[selected];test_scores['conservative']=test_scores[conservative]
        # Report separate training-selected families, never the outer-test winner.
        for family,prefixes in [('alignment',('shape_',)),('duration',('duration_','ordinal_')),('hsmm',('hsmm_',)),('rocket',('rocket_',))]:
            eligible=[k for k in validation_scores if any(p in k for p in prefixes)];choice=max(eligible,key=lambda k:inner_correct[k]);test_scores[family+'_selected']=test_scores[choice]
        selections.append(dict(subject=subject,held_round=held,training_rounds=sorted(set(rounds[train].tolist())),selected=selected,conservative=conservative,inner_correct=inner_correct,inner_n=len(truth),baseline_config=baseline.config,selection_note='V4 baseline specs were selected using the outer training rounds; all challenger/fusion choices also use only outer training labels. Inner baseline is an optimized training-validation reference, not an independent accuracy estimate.'))
        for method,score in test_scores.items():
            for i,guess in zip(test,score.argmax(1)):
                predictions.append(dict(subject=subject,round=int(held),position=rows[i]['position'],actual=rows[i]['word'],procedure=method,predicted=WORDS[guess],correct=WORDS[guess]==rows[i]['word']))
        joblib.dump(dict(baseline=baseline,models=fitted_models,selected=selected,conservative=conservative,subject=subject,training_rounds=sorted(set(rounds[train].tolist())),held_out_round=held),HERE/'models'/f'{subject}_held_round_{held}.joblib')
        print(subject,'round',held,'complete',round(time.monotonic()-start,1),'seconds',flush=True)
    pd.DataFrame(predictions).to_csv(HERE/'results'/f'{subject}_predictions.csv',index=False);pd.DataFrame(audits).to_csv(HERE/'results'/f'{subject}_detection_audit.csv',index=False)
    (HERE/'results'/f'{subject}_selection.json').write_text(json.dumps(selections,indent=2))
    (HERE/'results'/f'{subject}_input.json').write_text(json.dumps(dict(subject=subject,recording=str(folder),sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),seconds=time.monotonic()-start),indent=2))
    summary=pd.DataFrame(predictions).groupby('procedure').correct.sum();print(summary.to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.subject)
