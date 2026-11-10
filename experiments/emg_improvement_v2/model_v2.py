"""Readable V2 inference and saved V1/V2 subject-specific models.

Predictions accept measured feature arrays only. No actual word, template signal,
trial position or trial-specific template ID is accepted by the inference API.
"""
from pathlib import Path
import pickle,json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from scipy import signal,ndimage
from search_models import WORDS,vector
from elastic_models import distance
from evaluate_fusion import normalize,scores_for_split
from prepare_signals import causal

HERE=Path(__file__).resolve().parent


class WordModelV2:
    def __init__(self,alpha=10.,radius=0,emg_weight=0.):
        self.alpha=alpha;self.radius=radius;self.emg_weight=emg_weight

    def fit(self,belt_sequences,emg_features,labels):
        self.belt_sequences=np.array(belt_sequences)
        self.labels=np.array(labels)
        self.emg_models=[]
        for X in emg_features:
            scaler=StandardScaler().fit(X);z=scaler.transform(X)
            coefficients=np.linalg.solve(z@z.T+self.alpha*np.eye(len(z)),np.eye(8)[self.labels])
            self.emg_models.append(dict(scaler=scaler,training=z,coefficients=coefficients))
        return self

    def scores(self,belt_sequence,emg_features):
        belt=np.array([-np.mean([distance(belt_sequence,s,self.radius)
            for s,y in zip(self.belt_sequences,self.labels) if y==word]) for word in range(8)])
        emg=[]
        for model,features in zip(self.emg_models,emg_features):
            z=model['scaler'].transform(np.asarray(features)[None,:])
            emg.append(normalize((z@model['training'].T@model['coefficients'])[0]))
        belt=normalize(belt);emg=normalize(np.mean(emg,axis=0))
        return dict(belt=belt,emg=emg,combined=(1-self.emg_weight)*belt+self.emg_weight*emg)

    def predict(self,belt_sequence,emg_features):
        return {name:WORDS[int(values.argmax())] for name,values in self.scores(belt_sequence,emg_features).items()}


def extract_window(round_times,round_belt,round_emg,start,end,fs):
    """Process one full round, then extract one complete observed word window.

    Times/start/end use the same seconds axis. Provide data beginning at the round
    boundary, as used during evaluation. This is full-window offline classification.
    """
    times=np.asarray(round_times,float);belt=np.asarray(round_belt,float);emg=np.asarray(round_emg,float)
    low=causal(belt,fs,5,'lowpass',3);high=causal(low,fs,.03,'highpass',2)
    width=max(1,round(fs*.05))
    derivative=signal.lfilter(np.ones(width)/width,[1.],np.r_[0,np.diff(low)]*fs)
    step20=round(fs/20);n=len(times)//step20;bt=times[step20-1:n*step20:step20]
    B=np.column_stack([high,derivative])[:n*step20].reshape(n,step20,2).mean(1)
    mask=(bt>=start)&(bt<end);phase=(bt[mask]-start)/(end-start)
    v=B[mask];shape=(v-v.mean(0))/(v.std(0)+1e-8)
    seq32=np.column_stack([np.interp(np.linspace(0,1,32),phase,shape[:,j]) for j in range(2)])/np.sqrt(2)
    belt_sequence=np.column_stack([np.interp(np.linspace(0,1,96),np.linspace(0,1,32),seq32[:,j]) for j in range(2)])
    step=round(fs/50);n=len(times)//step;grid=times[step-1:n*step:step]
    trial_time=grid[(grid>=start)&(grid<end)]-start
    word=(times>=start)&(times<end);raw=emg[word];word_time=times[word]-start
    bp=causal(raw,fs,[20,450]);n=len(raw)//step
    blocks=np.abs(bp[:n*step]).reshape(n,step)
    robust=np.median(blocks,axis=1)/.6745
    bt=word_time[step-1:n*step:step]
    emg_features=[]
    for width in [13,25,51]:
        envelope=ndimage.median_filter(robust,size=width,mode='nearest')
        envelope=ndimage.gaussian_filter1d(envelope,sigma=3,mode='nearest')
        envelope=np.interp(trial_time,bt,envelope)
        emg_features.append(vector(trial_time,envelope,'shape32'))
    return belt_sequence,emg_features


def save_models():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'))
    features=pickle.load((HERE/'cache/feature_matrices.pkl').open('rb'))
    from elastic_models import sequence
    directory=HERE/'models_v2';directory.mkdir(exist_ok=True)
    manifest=[]
    weights=[0.,.1,.25,.5,.75,1.]
    for subject,data in subjects.items():
        trials=data['trials'];y=np.array([WORDS.index(t['word']) for t in trials]);g=np.array([t['round'] for t in trials])
        candidates=[]
        for radius in [0,1]:
            counts=np.zeros(len(weights),int)
            for held in [1,2,3]:
                train=np.flatnonzero(g!=held);test=np.flatnonzero(g==held)
                bs,es=scores_for_split(trials,features[subject],train,test,radius)
                for wi,w in enumerate(weights):counts[wi]+=int((((1-w)*bs+w*es).argmax(1)==y[test]).sum())
            for weight,count in zip(weights,counts):candidates.append((int(count),radius,weight))
        best=max(candidates,key=lambda x:x[0]);radius,weight=best[1:]
        sequences=[sequence(t,'v1_belt',False) for t in trials]
        ef=[features[subject][f'emg/median_abs_{width}/shape32'] for width in [13,25,51]]
        model=WordModelV2(radius=radius,emg_weight=weight).fit(sequences,ef,y)
        # Also save the default fixed belt matcher used in the main comparison.
        belt_model=WordModelV2(radius=0,emg_weight=0).fit(sequences,ef,y)
        joblib.dump(dict(model=model,belt_default=belt_model,subject=subject,words=WORDS,
            settings='20-450 Hz causal EMG, block median absolute amplitude, 260/500/1020 ms median smoothing, 32 points, ridge10; belt constrained L1 matching'),directory/(subject+'.joblib'))
        manifest.append(dict(subject=subject,filename=subject+'.joblib',emg_weight=weight,radius=radius,
                             selection_training_cv_correct=best[0],selection_training_cv_n=24,
                             note='Fitted on all 24 trials for future inference; CV above is training-only selection, not a fresh test'))
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Saved seven V2 models and fixed belt defaults.',flush=True)


if __name__=='__main__':
    # Keep a stable importable class path inside saved joblib artifacts.
    from model_v2 import save_models
    save_models()
