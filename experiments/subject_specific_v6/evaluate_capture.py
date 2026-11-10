"""Test rest-only capture extensions with train-round-selected padding."""
from pathlib import Path
import argparse,json,time
import offline_guard
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from baseline import System,Components,mix,WORDS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run(subject):
    assert subject in json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects'];start=time.monotonic();folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    data={seconds:read_recording(folder,seconds) for seconds in [0,1,2]};book=data[0]['codebook'];original=data[0]['rows'];rows={str(p):data[p]['rows'] for p in [0,1,2]};adaptive=[];latencies=[]
    for a,b in zip(original,data[2]['rows']):
        y=a['signal']['belt_rawlow'];floor=np.percentile(y,10);span=max(np.percentile(y,95)-floor,1e-8);active=np.median(y[-15:])>floor+.2*span
        adaptive.append(b if active else a);latencies.append(float(b['signal']['duration']-a['signal']['duration']) if active else 0.)
    rows['adaptive']=adaptive;predictions=[];choices=[]
    old=pd.read_csv(HERE/'results'/f'{subject}_predictions.csv');saved={}
    for held in [1,2,3]:
        outer={};validation={};truth=None
        for policy,current in rows.items():
            train=[r for r in current if r['round']!=held];test=[r for r in current if r['round']==held];system=System().fit(train,book);outer[policy]=system.all_scores([r['signal'] for r in test])['adaptive_belt'];saved[policy]=system
            inner=[];labels=[]
            for validation_round in sorted(set(r['round'] for r in train)):
                a=[r for r in train if r['round']!=validation_round];b=[r for r in train if r['round']==validation_round];m=Components().fit([r['signal'] for r in a],[r['word'] for r in a],book,system.config['breath_specs']);scores=m.scores([r['signal'] for r in b]);inner.append(mix(scores['B'],scores['C'],system.config['belt_breath_weight'],scores['C_valid']));labels.extend(WORDS.index(r['word']) for r in b)
            validation[policy]=int((np.concatenate(inner).argmax(1)==np.array(labels)).sum())
        reference=old[(old.procedure=='baseline')&(old['round']==held)].sort_values('position').predicted.tolist();assert [WORDS[g] for g in outer['0'].argmax(1)]==reference
        best=max(validation,key=validation.get);conservative=best if validation[best]>=validation['0']+2 else '0';outer['selected']=outer[best];outer['conservative']=outer[conservative]
        choices.append(dict(subject=subject,held_round=held,selected=best,conservative=conservative,inner_correct=validation,training_rounds=[g for g in [1,2,3] if g!=held]))
        for policy,scores in outer.items():
            effective=best if policy=='selected' else conservative if policy=='conservative' else policy
            for k,guess in enumerate(scores.argmax(1)):
                row=[r for r in original if r['round']==held][k];index=original.index(row);extra=latencies[index] if effective=='adaptive' else float(effective)
                predictions.append(dict(subject=subject,round=held,position=row['position'],actual=row['word'],policy=policy,predicted=WORDS[guess],correct=WORDS[guess]==row['word'],extra_capture_seconds=extra))
        joblib.dump(dict(subject=subject,held_out_round=held,systems=dict(saved),selected=best,conservative=conservative),HERE/'models'/f'{subject}_capture_held_round_{held}.joblib')
        print(subject,'capture round',held,'complete',round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(predictions).to_csv(HERE/'results'/f'{subject}_capture_predictions.csv',index=False);(HERE/'results'/f'{subject}_capture_selection.json').write_text(json.dumps(choices,indent=2))
    print(pd.DataFrame(predictions).groupby('policy').correct.sum().to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.subject)
