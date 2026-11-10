from pathlib import Path
import offline_guard
import json,time
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from structured import prepare,StructuredModel,CANDIDATES

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def run():
    begin=time.monotonic();subjects=json.loads((HERE/'cohort.json').read_text())['included_subjects'];rows=[];prepared={mode:[] for mode in ['belt','emg','combined']}
    for subject in subjects:
        folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'));data=read_recording(folder)
        for r in data['rows']:
            r['subject']=subject;rows.append(r)
            for mode in prepared:prepared[mode].append(prepare(r,mode,data['codebook']))
    person=np.array([r['subject'] for r in rows]);rounds=np.array([r['round'] for r in rows]);labels=np.array([r['word'] for r in rows]);ids=np.arange(len(rows));cache={};predictions=[];selections=[];candidate_results=[]
    folds=[('unseen_subject',s,ids[person!=s],ids[person==s]) for s in subjects]+[('pooled_held_round',str(r),ids[rounds!=r],ids[rounds==r]) for r in [1,2,3]]
    def fitted(indices,mode,kind,weight):
        key=tuple(indices),mode,kind
        if key not in cache:cache[key]=StructuredModel().fit(prepared[mode],rows,indices,kind,weight)
        model=cache[key];model.weight=weight;return model
    for protocol,held,train,test in folds:
        assert not set(train)&set(test)
        if protocol=='unseen_subject':assert not set(person[train])&set(person[test])
        for mode in prepared:
            scores=[]
            for kind,weight in CANDIDATES:
                correct=[]
                for subject in sorted(set(person[train])):
                    a=train[person[train]!=subject];b=train[person[train]==subject];model=fitted(a,mode,kind,weight)
                    correct.extend(model.predict_prepared(prepared[mode][i])==labels[i] for i in b)
                scores.append(float(np.mean(correct)))
            chosen=int(np.argmax(scores));selections.append(dict(protocol=protocol,held_out=held,mode=mode,kind=CANDIDATES[chosen][0],weight=CANDIDATES[chosen][1],inner_accuracy=scores[chosen]))
            for ci,(kind,weight) in enumerate(CANDIDATES):
                model=fitted(train,mode,kind,weight);guess=[model.predict_prepared(prepared[mode][i]) for i in test]
                candidate_results.append(dict(protocol=protocol,held_out=held,mode=mode,kind=kind,weight=weight,correct=sum(g==labels[i] for i,g in zip(test,guess)),n=len(test)))
                if ci==chosen:
                    for i,g in zip(test,guess):predictions.append(dict(protocol=protocol,held_out=held,mode=mode,subject=person[i],round=int(rounds[i]),position=rows[i]['position'],actual=labels[i],predicted=g,correct=g==labels[i],kind=kind,weight=weight))
        cache.clear();pd.DataFrame(predictions).to_csv(HERE/'results/structured_predictions.csv',index=False);print('structured',protocol,held,round(time.monotonic()-begin,1),'seconds',flush=True)
    frame=pd.DataFrame(predictions)
    for groups,name in [(['protocol','mode'],'structured_accuracy.csv'),(['protocol','mode','subject'],'structured_accuracy_by_subject.csv')]:
        s=frame.groupby(groups).correct.agg(['sum','size']);s['accuracy_percent']=100*s['sum']/s['size'];s.to_csv(HERE/'results'/name)
    (HERE/'results/structured_selection.json').write_text(json.dumps(selections,indent=2));c=pd.DataFrame(candidate_results);c.to_csv(HERE/'results/structured_candidates.csv',index=False)
    configs=[]
    for mode in prepared:
        s=c[(c.protocol=='unseen_subject')&(c['mode']==mode)].groupby(['kind','weight'])[['correct','n']].sum();s['accuracy']=s.correct/s.n
        kind,weight=max(CANDIDATES,key=lambda k:s.loc[k,'accuracy']);model=StructuredModel().fit(prepared[mode],rows,ids,kind,weight);joblib.dump(model,HERE/'models'/f'structured_{mode}.joblib');configs.append(dict(mode=mode,kind=kind,weight=weight,n_breaths=model.model['n_breaths']))
    (HERE/'models/structured_configurations.json').write_text(json.dumps(configs,indent=2));print(frame.groupby(['protocol','mode']).correct.agg(['sum','size','mean']).to_string(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
