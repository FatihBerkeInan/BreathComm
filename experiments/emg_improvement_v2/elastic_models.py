"""Constrained waveform matching; small warps preserve word-specific pauses."""
from pathlib import Path
import pickle,json
import numpy as np,pandas as pd
from scipy import ndimage
from numba import njit

HERE=Path(__file__).resolve().parent
WORDS=['YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM']


@njit
def distance(a,b,radius):
    n=len(a);d=np.full((n+1,n+1),np.inf);d[0,0]=0.
    for i in range(1,n+1):
        for j in range(max(1,i-radius),min(n,i+radius)+1):
            cost=np.mean(np.abs(a[i-1]-b[j-1]))
            d[i,j]=cost+min(d[i-1,j],d[i,j-1],d[i-1,j-1])
    return d[n,n]/(2*n)


def sequence(trial,bank,derivative):
    if bank=='v1_belt':
        s=trial['original']['series'][0]
        return np.column_stack([np.interp(np.linspace(0,1,96),np.linspace(0,1,len(s)),s[:,j]) for j in range(2)])
    if bank=='belt_rawlow':y=trial['belt_rawlow']
    else:y=trial['banks'][bank]
    y=np.log1p(np.maximum(y-np.percentile(y,10),0)) if bank!='belt_rawlow' else y
    y=ndimage.gaussian_filter1d(y,sigma=5,mode='nearest')
    y=(y-y.mean())/(y.std()+1e-8)
    out=np.interp(np.linspace(0,1,96),trial['time']/trial['duration'],y)[:,None]
    if derivative:
        d=np.gradient(out[:,0]);d=(d-d.mean())/(d.std()+1e-8)
        out=np.column_stack([out,d*.5])
    return out


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'));names=list(subjects)
    banks=['v1_belt','belt_rawlow','rms20_100','rms80_250_notch_baseline','median_abs_13','median_abs_25','median_abs_51']
    specs=[dict(feature='elastic/'+b,model=f'dtwL1_r{r}_derivative{derivative}',bank=b,radius=r,derivative=derivative)
           for b in banks for r in [0,1,3,6,12] for derivative in [False,True] if b!='v1_belt' or not derivative]
    outer=np.empty((len(specs),7,24,8),np.float32);inner=np.zeros((len(specs),7,3),np.int16)
    labels=np.array([[WORDS.index(t['word']) for t in subjects[s]['trials']] for s in names])
    for c,spec in enumerate(specs):
        for si,subject in enumerate(names):
            trials=subjects[subject]['trials'];g=np.array([t['round'] for t in trials]);y=labels[si]
            sequences=[sequence(t,spec['bank'],spec['derivative']) for t in trials]
            d=np.zeros((24,24))
            for i in range(24):
                for j in range(i):d[i,j]=d[j,i]=distance(sequences[i],sequences[j],spec['radius'])
            def scores(train,test):
                return np.column_stack([-d[np.ix_(test,train[y[train]==word])].mean(1) for word in range(8)])
            for held in [1,2,3]:
                tr=np.flatnonzero(g!=held);te=np.flatnonzero(g==held);outer[c,si,te]=scores(tr,te)
                for va in (q for q in [1,2,3] if q!=held):
                    a=np.flatnonzero((g!=held)&(g!=va));b=np.flatnonzero(g==va)
                    inner[c,si,held-1]+=int((scores(a,b).argmax(1)==y[b]).sum())
        if c%10==0:print('Elastic',c+1,'/',len(specs),flush=True)
    np.savez_compressed(HERE/'cache/elastic_scores.npz',outer=outer,inner=inner)
    (HERE/'elastic_manifest.json').write_text(json.dumps(specs,indent=2))
    totals=(outer.argmax(3)==labels[None,:,:]).sum((1,2))
    scores=pd.DataFrame([dict(**s,correct=int(n),n=168) for s,n in zip(specs,totals)])
    scores.to_csv(HERE/'elastic_candidates.csv',index=False)
    print(scores.sort_values('correct',ascending=False).head(12).to_string(index=False),flush=True)


if __name__=='__main__':run()
