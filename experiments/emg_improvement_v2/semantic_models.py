"""Test the user's three-size/three-duration breath-code hypothesis explicitly.

All eight class template definitions are a known experiment codebook. Only TRAINING
trials supply template labels to fit breath-category models. At inference all eight
possible word codes are scored; the actual trial's template is never supplied.
"""
from pathlib import Path
import json,pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from search_models import event_features,WORDS

HERE=Path(__file__).resolve().parent
DEPTH={'S':0,'M':1,'D':2};LENGTH={'short':0,'normal':1,'long':2}


def breath_data(trials,bank):
    rows=[];events=[]
    for trial in trials:
        y=trial['banks'][bank]
        event=event_features(trial['time'],y)[0]
        scale=max(np.percentile(y,95)-np.percentile(y,10),1e-8)
        total=np.trapz(np.maximum(y-np.percentile(y,10),0),trial['time'])
        per=[]
        for j in range(3):
            b=event[6+10*j:6+10*(j+1)]
            per.append(np.r_[b[4:],np.log1p(b[6]*scale),np.log1p(b[7]*total),b[0]])
        rows.append(per);events.append(event)
    return np.array(rows),np.array(events)


def category_fit(X,y,test,C):
    if len(np.unique(y))==1:
        result=np.full((len(test),3),1e-5);result[:,y[0]]=1
        return result
    model=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=500,random_state=17))
    model.fit(X,y)
    p=np.full((len(test),3),1e-5)
    p[:,model[-1].classes_]=model.predict_proba(test)
    return p


def predict(subject,trials,bank,train,test,C,gap_weight):
    X,events=breath_data(trials,bank)
    # Each measured burst is weakly paired with its ordered training template breath.
    depth=np.array([[DEPTH[b['depth']] for b in trials[i]['template']['breaths']] for i in train])
    length=np.array([[LENGTH[b['length']] for b in trials[i]['template']['breaths']] for i in train])
    a=X[train].reshape(-1,X.shape[-1]);b=X[test].reshape(-1,X.shape[-1])
    pd=category_fit(a,depth.ravel(),b,C).reshape(len(test),3,3)
    pl=category_fit(a,length.ravel(),b,C).reshape(len(test),3,3)
    code=subject['meta']['templates']
    # Predict intended gaps using TRAINING code labels, then compare all known codes.
    targets=np.array([[trials[i]['template']['breaths'][j]['inactive_s'] for j in (0,1)] for i in train])
    model=make_pipeline(StandardScaler(),Ridge(alpha=10.))
    model.fit(events[train],targets)
    gaps=model.predict(events[test]);scale=np.std(targets,axis=0)+.2
    scores=np.zeros((len(test),8))
    for c,word in enumerate(WORDS):
        breaths=code[word]['breaths']
        for j in range(3):
            scores[:,c]+=np.log(pd[:,j,DEPTH[breaths[j]['depth']]]+1e-6)
            scores[:,c]+=np.log(pl[:,j,LENGTH[breaths[j]['length']]]+1e-6)
        expected=np.array([b['inactive_s'] for b in breaths[:2]])
        scores[:,c]-=gap_weight*np.sum(((gaps-expected)/scale)**2,axis=1)
    return scores


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'));names=list(subjects)
    banks=['rms20_100','rms40_250_notch','rms80_250_notch','arv40_250_notch',
           'gated_rms20_250','gated_rms20_250_baseline']
    specs=[dict(feature='semantic/'+b,model=f'category_C{C}_gap{w}',bank=b,C=C,gap_weight=w)
           for b in banks for C in [.1,1.] for w in [0.,.5,2.]]
    outer=np.empty((len(specs),len(names),24,8),np.float32)
    inner=np.zeros((len(specs),len(names),3),np.int16)
    labels=np.array([[WORDS.index(t['word']) for t in subjects[s]['trials']] for s in names])
    for k,spec in enumerate(specs):
        for si,name in enumerate(names):
            trials=subjects[name]['trials'];groups=np.array([t['round'] for t in trials])
            for held in (1,2,3):
                tr=np.flatnonzero(groups!=held);te=np.flatnonzero(groups==held)
                outer[k,si,te]=predict(subjects[name],trials,spec['bank'],tr,te,spec['C'],spec['gap_weight'])
                for va in (g for g in (1,2,3) if g!=held):
                    a=np.flatnonzero((groups!=held)&(groups!=va));b=np.flatnonzero(groups==va)
                    pred=predict(subjects[name],trials,spec['bank'],a,b,spec['C'],spec['gap_weight']).argmax(1)
                    inner[k,si,held-1]+=int((pred==labels[si,b]).sum())
        if k%6==0:print('Semantic candidate',k+1,'/',len(specs),flush=True)
    np.savez_compressed(HERE/'cache/semantic_scores.npz',outer=outer,inner=inner)
    (HERE/'semantic_manifest.json').write_text(json.dumps(specs,indent=2))
    totals=(outer.argmax(3)==labels[None,:,:]).sum((1,2))
    pd.DataFrame([dict(**s,correct=int(n),n=168) for s,n in zip(specs,totals)]).to_csv(HERE/'semantic_candidates.csv',index=False)
    print('Best fixed semantic score (exploratory):',max(totals),'/168',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
