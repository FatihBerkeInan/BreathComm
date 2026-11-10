"""Add breath-category/timing evidence to V2 belt scores; tune weight on training only."""
from pathlib import Path
import sys,json,pickle
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import run_breath_decoder as decoder
sys.path.insert(0,str(decoder.V2))
from evaluate_fusion import scores_for_split,normalize

HERE=Path(__file__).resolve().parent


def run():
    subjects=pickle.load((decoder.V2/'cache/signals.pkl').open('rb'))
    v2_features=pickle.load((decoder.V2/'cache/feature_matrices.pkl').open('rb'))
    selections=pd.read_csv(HERE/'training_selection.csv')
    rows=[];choices=[]
    for subject,data in subjects.items():
        trials=data['trials'];groups=np.array([t['round'] for t in trials]);labels=np.array([decoder.WORDS.index(t['word']) for t in trials])
        for sensor in decoder.SENSORS:
            events=[decoder.candidates(t,sensor) for t in trials]
            features=[np.vstack([decoder.breath_features(t,e,sensor) for e in ev]) if ev else np.empty((0,0)) for t,ev in zip(trials,events)]
            for held in [1,2,3]:
                spec=selections[(selections.subject==subject)&(selections.sensor==sensor)&(selections.test_round==held)].iloc[0]
                weights=[0.,.1,.25,.5,.75,1.];correct=np.zeros(len(weights),int)
                for va in (g for g in [1,2,3] if g!=held):
                    train=np.flatnonzero((groups!=held)&(groups!=va));test=np.flatnonzero(groups==va)
                    model=decoder.fit_model(trials,events,features,train,spec.kind,sensor)
                    base,_=scores_for_split(trials,v2_features[subject],train,test,0)
                    post=np.array([decoder.decode(model,events[i],features[i],data['meta']['templates'],spec.gap_weight)[1] for i in test])
                    semantic=normalize(np.log(post+1e-8))
                    valid=np.ptp(post,axis=1)>1e-8
                    for wi,w in enumerate(weights):
                        combined=np.where(valid[:,None],(1-w)*base+w*semantic,base)
                        correct[wi]+=int((combined.argmax(1)==labels[test]).sum())
                weight=weights[int(np.argmax(correct))]
                train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
                model=decoder.fit_model(trials,events,features,train,spec.kind,sensor)
                base,_=scores_for_split(trials,v2_features[subject],train,test,0)
                post=np.array([decoder.decode(model,events[i],features[i],data['meta']['templates'],spec.gap_weight)[1] for i in test])
                scores=np.where((np.ptp(post,axis=1)>1e-8)[:,None],
                    (1-weight)*base+weight*normalize(np.log(post+1e-8)),base)
                choices.append(dict(subject=subject,breath_sensor=sensor,test_round=held,breath_weight=weight,inner_correct=int(max(correct))))
                for i,guess in zip(test,scores.argmax(1)):
                    rows.append(dict(subject=subject,breath_sensor=sensor,round=held,position=trials[i]['position'],
                        actual=trials[i]['word'],predicted=decoder.WORDS[guess],correct=bool(guess==labels[i])))
        print('Hybrid',subject,flush=True)
    pd.DataFrame(rows).to_csv(HERE/'hybrid_predictions.csv',index=False)
    pd.DataFrame(choices).to_csv(HERE/'hybrid_training_selection.csv',index=False)
    summary=pd.DataFrame(rows).groupby(['breath_sensor','subject']).correct.agg(['sum','size'])
    summary.to_csv(HERE/'hybrid_accuracy.csv')
    print('TOTAL',pd.DataFrame(rows).groupby('breath_sensor').correct.agg(['sum','size']).to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
