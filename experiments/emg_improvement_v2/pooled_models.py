"""Pooled template-code learning with simultaneous held-out rounds for all people.

True word/template labels are supplied only for TRAINING trials. At prediction time
all eight allowed codes from a subject's known mapping compete. No trial-specific
target, template, duration or observed test label is an input.
"""
from pathlib import Path
import json,os,pickle,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits
from search_models import WORDS

HERE=Path(__file__).resolve().parent


def predict(X,y,person,train,test,model,normalize):
    # Subject normalization is fitted exclusively on that person's TRAINING data.
    X=X.copy()
    if normalize:
        for who in np.unique(person):
            a=train[person[train]==who];mask=person==who
            scaler=StandardScaler().fit(X[a]);X[mask]=scaler.transform(X[mask])
    scaler=StandardScaler().fit(X[train]);x=scaler.transform(X[train]);xt=scaler.transform(X[test])
    if model.startswith('ridge'):
        alpha=float(model.split('_')[1]);target=np.eye(12)[y[train]]
        operator=np.linalg.solve(x@x.T+alpha*np.eye(len(train)),(xt@x.T).T).T
        return operator@target
    if model=='centroid':
        centers=np.vstack([x[y[train]==c].mean(0) for c in range(12)])
        return -((xt[:,None]-centers[None,:])**2).mean(2)
    if model.startswith('svm'):
        fit=SVC(C=float(model.split('_')[1]),class_weight='balanced',kernel='rbf',decision_function_shape='ovr')
    elif model=='lda':fit=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    elif model=='trees':fit=ExtraTreesClassifier(n_estimators=96,max_features=.7,class_weight='balanced',random_state=41,n_jobs=1)
    else:raise ValueError(model)
    fit.fit(x,y[train]);out=np.full((len(test),12),-1e6)
    scores=fit.predict_proba(xt) if hasattr(fit,'predict_proba') else fit.decision_function(xt)
    out[:,fit.classes_]=scores
    return out


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'));names=list(subjects)
    features=pickle.load((HERE/'cache/feature_matrices.pkl').open('rb'))
    trials=[t for d in subjects.values() for t in d['trials']]
    person=np.repeat(np.arange(7),24);groups=np.array([t['round'] for t in trials])
    y=np.array([int(t['template_id'][1:])-1 for t in trials])
    labels=np.array([WORDS.index(t['word']) for t in trials])
    allowed=np.array([[int(subjects[names[p]]['meta']['mapping'][w][1:])-1 for w in WORDS] for p in person])
    fnames=['v1_emg','v1_belt','belt/events','belt/shape_events']
    for bank in ['rms20_100','rms40_250_notch','rms80_250_notch','gated_rms20_250',
                 'gated_rms20_250_baseline','arv40_250_notch','rms80_250_notch_baseline']:
        for kind in ['events','shape32','shape_events']:fnames.append(f'emg/{bank}/{kind}')
    fnames+=['emg/multiband/shape_events']
    matrices={f:np.vstack([features[s][f] for s in names]) for f in fnames}
    # Combining input features happens before label fitting, with sensor groups balanced.
    for f in ['v1_emg','emg/rms80_250_notch_baseline/shape_events','emg/gated_rms20_250/shape_events']:
        key='combined/'+f
        matrices[key]=np.column_stack([matrices['v1_belt'],matrices[f]])
        fnames.append(key)
    models=['ridge_10','ridge_100','svm_1','svm_10','lda','trees']
    specs=[dict(feature=f,model=m,subject_normalize=b) for f in fnames for b in [False,True] for m in models]
    (HERE/'pooled_manifest.json').write_text(json.dumps(specs,indent=2))
    outer=np.empty((len(specs),168,8),np.float32)
    inner=np.zeros((len(specs),3),np.int16)
    start=time.monotonic()
    for c,spec in enumerate(specs):
        X=matrices[spec['feature']]
        for held in (1,2,3):
            train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
            scores=predict(X,y,person,train,test,spec['model'],spec['subject_normalize'])
            outer[c,test]=np.take_along_axis(scores,allowed[test],axis=1)
            for va in (g for g in (1,2,3) if g!=held):
                it=np.flatnonzero((groups!=held)&(groups!=va));iv=np.flatnonzero(groups==va)
                scores=predict(X,y,person,it,iv,spec['model'],spec['subject_normalize'])
                pred=np.take_along_axis(scores,allowed[iv],axis=1).argmax(1)
                inner[c,held-1]+=int((pred==labels[iv]).sum())
        if c%24==0:print('Pooled',c+1,'/',len(specs),f'{time.monotonic()-start:.1f}s',flush=True)
    np.savez_compressed(HERE/'cache/pooled_scores.npz',outer=outer,inner=inner,labels=labels,groups=groups,person=person)
    rows=[];sel=[]
    specs_df=pd.DataFrame(specs)
    for family,mask in [('EMG',specs_df.feature.str.startswith('emg/') | (specs_df.feature=='v1_emg')),
                        ('Belt',specs_df.feature.str.startswith('belt/') | (specs_df.feature=='v1_belt')),
                        ('Combined',specs_df.feature.str.startswith('combined/'))]:
        ids=np.flatnonzero(mask)
        for held in (1,2,3):
            chosen=ids[np.argmax(inner[ids,held-1])];test=np.flatnonzero(groups==held)
            sel.append(dict(family=family,test_round=held,candidate=int(chosen),**specs[chosen]))
            for i,guess in zip(test,outer[chosen,test].argmax(1)):
                rows.append(dict(family=family,subject=names[person[i]],round=held,
                    position=trials[i]['position'],actual=WORDS[labels[i]],predicted=WORDS[guess],correct=bool(guess==labels[i])))
    pd.DataFrame(rows).to_csv(HERE/'pooled_predictions.csv',index=False)
    pd.DataFrame(sel).to_csv(HERE/'pooled_selections.csv',index=False)
    totals=(outer.argmax(2)==labels[None,:]).sum(1)
    pd.DataFrame([dict(**spec,correct=int(n),n=168) for spec,n in zip(specs,totals)]).to_csv(HERE/'pooled_candidates.csv',index=False)
    print(pd.DataFrame(rows).groupby(['family','subject']).correct.agg(['sum','size']).to_string(),flush=True)
    print('TOTALS',pd.DataFrame(rows).groupby('family').correct.agg(['sum','size']).to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
