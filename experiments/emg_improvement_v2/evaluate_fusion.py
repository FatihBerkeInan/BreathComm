"""Evaluate robust EMG, timing-preserving belt matching, and training-only fusion."""
from pathlib import Path
import json,pickle
import numpy as np,pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from search_models import fit_scores,WORDS
from elastic_models import sequence,distance

HERE=Path(__file__).resolve().parent


def normalize(scores):
    return (scores-scores.mean(-1,keepdims=True))/(scores.std(-1,keepdims=True)+1e-8)


def scores_for_split(trials,features,train,test,radius=0,alpha=10):
    labels=np.array([WORDS.index(t['word']) for t in trials])
    emg=[]
    for bank in ['median_abs_13','median_abs_25','median_abs_51']:
        X=features[f'emg/{bank}/shape32']
        emg.append(normalize(fit_scores(X,labels,train,test,f'ridge_{alpha}')))
    es=np.mean(emg,axis=0)
    seq=[sequence(t,'v1_belt',False) for t in trials]
    bs=np.column_stack([[-np.mean([distance(seq[i],seq[j],radius) for j in train if labels[j]==word])
                         for i in test] for word in range(8)])
    return normalize(bs),normalize(es)


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'))
    features=pickle.load((HERE/'cache/feature_matrices.pkl').open('rb'))
    rows=[];selections=[]
    weights=[0.,.1,.25,.5,.75,1.]
    outer_scores={}
    for subject,data in subjects.items():
        trials=data['trials'];g=np.array([t['round'] for t in trials])
        labels=np.array([WORDS.index(t['word']) for t in trials])
        outer_scores[subject]=[]
        for held in (1,2,3):
            train=np.flatnonzero(g!=held);test=np.flatnonzero(g==held)
            # Tune radius and modality weight on the two training rounds only.
            candidates=[]
            for radius in [0,1]:
                correct=np.zeros(len(weights),int)
                emg_alpha_scores=np.zeros(3,int)
                for va in (q for q in (1,2,3) if q!=held):
                    a=np.flatnonzero((g!=held)&(g!=va));b=np.flatnonzero(g==va)
                    bs,es=scores_for_split(trials,features[subject],a,b,radius)
                    for wi,weight in enumerate(weights):
                        correct[wi]+=int((((1-weight)*bs+weight*es).argmax(1)==labels[b]).sum())
                for weight,n in zip(weights,correct):candidates.append((int(n),radius,weight))
            # Candidate order breaks ties toward no warping and less noisy EMG.
            chosen=max(candidates,key=lambda x:x[0])
            radius,weight=chosen[1:]
            bs,es=scores_for_split(trials,features[subject],train,test,radius)
            fixed_belt,fixed_emg=scores_for_split(trials,features[subject],train,test,0)
            outputs={'EMG_robust_fixed':fixed_emg,'Belt_timing_fixed':fixed_belt,
                     'Combined_training_selected':(1-weight)*bs+weight*es}
            selections.append(dict(subject=subject,test_round=held,warp_radius=radius,
                emg_weight=weight,training_cv_correct=chosen[0],training_cv_n=len(train)))
            for name,scores in outputs.items():
                for i,guess in zip(test,scores.argmax(1)):
                    rows.append(dict(procedure=name,subject=subject,round=held,position=trials[i]['position'],
                        actual=WORDS[labels[i]],predicted=WORDS[guess],correct=bool(guess==labels[i])))
            outer_scores[subject].append(dict(test=test,belt=bs,emg=es))
    frame=pd.DataFrame(rows);frame.to_csv(HERE/'v2_final_predictions.csv',index=False)
    pd.DataFrame(selections).to_csv(HERE/'v2_fusion_selection.csv',index=False)
    summary=frame.groupby(['procedure','subject']).correct.agg(['sum','size'])
    summary['accuracy_percent']=100*summary['sum']/summary['size']
    summary.to_csv(HERE/'v2_final_accuracy.csv')
    print(summary.to_string(),flush=True)
    print('TOTALS',frame.groupby('procedure').correct.agg(['sum','size']).to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
