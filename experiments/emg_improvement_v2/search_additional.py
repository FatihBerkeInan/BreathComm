from pathlib import Path
import json,os,pickle
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from search_models import vector,fit_scores,WORDS,MODEL_NAMES

HERE=Path(__file__).resolve().parent


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'));names=list(subjects)
    features=pickle.load((HERE/'cache/feature_matrices.pkl').open('rb'))
    added=[]
    for subject,data in subjects.items():
        trials=data['trials'];current=features[subject]
        for bank in ['ecgsub_rms250','ecgsub_arv250','median_abs_13','median_abs_25','median_abs_51']:
            for kind in ['shape16','shape32','events','shape_events','summary']:
                key=f'emg/{bank}/{kind}'
                current[key]=np.vstack([vector(t['time'],t['banks'][bank],kind) for t in trials])
                if subject==names[0]:added.append(key)
        for source in ['belt_rawlow','emg_motion']:
            for kind in ['shape16','shape32','events','shape_events']:
                key=f'{source}/{kind}'
                current[key]=np.vstack([vector(t['time'],t[source]-min(t[source]),kind) for t in trials])
                if subject==names[0]:added.append(key)
    specifications=[dict(feature=f,model=m) for f in added for m in MODEL_NAMES+(['trees'] if f.endswith(('events','summary')) else [])]
    outer=np.empty((len(specifications),7,24,8),np.float32);inner=np.zeros((len(specifications),7,3),np.int16)
    labels=np.array([[WORDS.index(t['word']) for t in subjects[s]['trials']] for s in names])
    for c,spec in enumerate(specifications):
        for si,subject in enumerate(names):
            X=features[subject][spec['feature']];y=labels[si];g=np.array([t['round'] for t in subjects[subject]['trials']])
            for held in (1,2,3):
                a=np.flatnonzero(g!=held);b=np.flatnonzero(g==held)
                outer[c,si,b]=fit_scores(X,y,a,b,spec['model'])
                for va in (q for q in (1,2,3) if q!=held):
                    a=np.flatnonzero((g!=held)&(g!=va));b=np.flatnonzero(g==va)
                    inner[c,si,held-1]+=int((fit_scores(X,y,a,b,spec['model']).argmax(1)==y[b]).sum())
        if c%40==0:print('Additional candidate',c+1,'/',len(specifications),flush=True)
    np.savez_compressed(HERE/'cache/additional_scores.npz',outer=outer,inner=inner)
    (HERE/'additional_manifest.json').write_text(json.dumps(specifications,indent=2))
    with (HERE/'cache/feature_matrices.pkl').open('wb') as f:pickle.dump(features,f)
    totals=(outer.argmax(3)==labels[None,:,:]).sum((1,2))
    scores=pd.DataFrame([dict(**s,correct=int(n),n=168) for s,n in zip(specifications,totals)])
    scores.to_csv(HERE/'additional_candidates.csv',index=False)
    print(scores.sort_values('correct',ascending=False).head(15).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
