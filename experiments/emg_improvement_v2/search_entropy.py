from pathlib import Path
import pickle,json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from search_models import vector,fit_scores,WORDS
HERE=Path(__file__).resolve().parent


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'));names=list(subjects)
    features=pickle.load((HERE/'cache/feature_matrices.pkl').open('rb'))
    keys=[]
    for name,data in subjects.items():
        for bank in [n for n in data['trials'][0]['banks'] if n.startswith('entropy_')]:
            for kind in ['shape16','shape32','events','shape_events','summary']:
                key='emg/'+bank+'/'+kind
                features[name][key]=np.vstack([vector(t['time'],t['banks'][bank],kind) for t in data['trials']])
                if name==names[0]:keys.append(key)
    specs=[dict(feature=k,model=m) for k in keys for m in ['centroid','ridge_1','ridge_10','ridge_100','svm_1','svm_10']]
    outer=np.empty((len(specs),7,24,8),np.float32);inner=np.zeros((len(specs),7,3),np.int16)
    labels=np.array([[WORDS.index(t['word']) for t in subjects[s]['trials']] for s in names])
    for c,spec in enumerate(specs):
        for si,subject in enumerate(names):
            X=features[subject][spec['feature']];y=labels[si];g=np.array([t['round'] for t in subjects[subject]['trials']])
            for held in (1,2,3):
                a=np.flatnonzero(g!=held);b=np.flatnonzero(g==held)
                outer[c,si,b]=fit_scores(X,y,a,b,spec['model'])
                for va in (q for q in (1,2,3) if q!=held):
                    a=np.flatnonzero((g!=held)&(g!=va));b=np.flatnonzero(g==va)
                    inner[c,si,held-1]+=int((fit_scores(X,y,a,b,spec['model']).argmax(1)==y[b]).sum())
        if c%30==0:print('Entropy candidate',c+1,'/',len(specs),flush=True)
    np.savez_compressed(HERE/'cache/entropy_scores.npz',outer=outer,inner=inner)
    (HERE/'entropy_manifest.json').write_text(json.dumps(specs,indent=2))
    with (HERE/'cache/feature_matrices.pkl').open('wb') as f:pickle.dump(features,f)
    totals=(outer.argmax(3)==labels[None,:,:]).sum((1,2))
    frame=pd.DataFrame([dict(**s,correct=int(n),n=168) for s,n in zip(specs,totals)])
    frame.to_csv(HERE/'entropy_candidates.csv',index=False)
    print(frame.sort_values('correct',ascending=False).head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
