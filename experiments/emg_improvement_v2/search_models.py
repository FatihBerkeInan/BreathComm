"""Frozen sensor feature families, training-only model tuning, and full audit trail.

No target waveform, template ID, word order, or window duration enters these features.
Window duration is used only to normalize measured time positions, as in V1.
"""
from pathlib import Path
from itertools import combinations
import json
import os
import pickle
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
import pandas as pd
from scipy import signal, ndimage
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
WORDS=['YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM']
MODEL_NAMES=['centroid','ridge_1','ridge_10','ridge_100','svm_1','svm_10']


def event_features(t, y):
    """Sensor-only top-three burst amplitudes, widths, areas, durations and gaps."""
    dt=float(np.median(np.diff(t)))
    baseline=np.percentile(y,10)
    y=np.maximum(y-baseline,0)
    scale=max(float(np.percentile(y,95)),1e-8)
    z=y/scale
    # Suppress cardiac-scale envelope fluctuations before detecting respiratory bursts.
    z=ndimage.gaussian_filter1d(z, sigma=.2/dt, mode='nearest')
    peaks,info=signal.find_peaks(z,distance=max(1,round(.6/dt)),prominence=.12,
                                width=max(1,round(.15/dt)))
    count=len(peaks)
    if count:
        selected=np.argsort(info['prominences'])[-3:]
        selected=selected[np.argsort(peaks[selected])]
        peaks=peaks[selected]
        widths,_,left,right=signal.peak_widths(z,peaks,rel_height=.8)
        half,_,_,_=signal.peak_widths(z,peaks,rel_height=.5)
    duration=max(float(t[-1]-t[0]),dt)
    total=np.trapz(y,t)+1e-8
    values=[min(count,10), np.std(z), np.mean(z),np.percentile(z,90),
            float(np.trapz(z,t)/duration),float(np.dot(z,t)/(z.sum()+1e-8)/duration)]
    names=['burst_count','smoothed_std','smoothed_mean','smoothed_p90','mean_area','center_of_activity']
    starts=[];ends=[];heights=[];areas=[]
    for j in range(3):
        if j<len(peaks):
            p=peaks[j];a=max(0,int(np.floor(left[j])));b=min(len(z)-1,int(np.ceil(right[j])))
            height=z[p];area=np.trapz(y[a:b+1],t[a:b+1])/total
            record=[1,t[p]/duration,t[a]/duration,t[b]/duration,
                    (t[b]-t[a])/duration,half[j]*dt/duration,height,area,
                    height/max((t[p]-t[a]),dt),height/max((t[b]-t[p]),dt)]
            starts.append(t[a]);ends.append(t[b]);heights.append(height);areas.append(area)
        else:
            record=[0]*10
        values.extend(record)
        names.extend([f'burst{j+1}_{key}' for key in ['present','peak_time','onset','offset','width80',
                     'width50','height','area_fraction','rise_rate','fall_rate']])
    for j in range(2):
        gap=max(0,starts[j+1]-ends[j])/duration if j+1<len(starts) else 0
        values.append(gap);names.append(f'gap{j+1}')
    values.extend([heights[1]/(heights[0]+1e-6) if len(heights)>1 else 0,
                   heights[2]/(heights[0]+1e-6) if len(heights)>2 else 0,
                   areas[1]/(areas[0]+1e-6) if len(areas)>1 else 0,
                   areas[2]/(areas[0]+1e-6) if len(areas)>2 else 0])
    names.extend(['height2_over_1','height3_over_1','area2_over_1','area3_over_1'])
    return np.clip(values,-1e4,1e4),names


def vector(t,y,kind):
    duration=max(float(t[-1]-t[0]),1e-6)
    z=(y-y.mean())/(y.std()+1e-8)
    positive=np.maximum(y-np.percentile(y,10),0)
    weight=positive/(positive.sum()+1e-8)
    phase=t/duration
    stats=np.r_[np.log1p(np.percentile(y,[5,25,50,75,95])),np.log1p(y.std()),
        np.sum(weight*phase),np.sum(weight*(phase-np.sum(weight*phase))**2),
        *[positive[a:b].sum()/(positive.sum()+1e-8)
          for a,b in zip(np.linspace(0,len(y),7,dtype=int)[:-1],np.linspace(0,len(y),7,dtype=int)[1:])]]
    if kind=='events':return event_features(t,y)[0]
    if kind=='summary':return stats
    count=16 if kind=='shape16' else 32
    shape=np.interp(np.linspace(0,1,count),phase,z)
    if kind=='shape_events':return np.r_[shape,stats,event_features(t,y)[0]]
    return np.r_[shape,stats]


def fit_scores(X,y,train,test,model):
    scaler=StandardScaler().fit(X[train])
    x=scaler.transform(X[train]);xt=scaler.transform(X[test]);yt=y[train]
    if model.startswith('ridge'):
        alpha=float(model.split('_')[1])
        operator=np.linalg.solve(x@x.T+alpha*np.eye(len(train)),(xt@x.T).T).T
        return operator@np.eye(8)[yt]
    if model=='centroid':
        centers=np.vstack([x[yt==c].mean(0) for c in range(8)])
        return -((xt[:,None,:]-centers[None,:,:])**2).mean(2)
    if model.startswith('svm'):
        model=SVC(C=float(model.split('_')[1]),kernel='rbf',gamma='scale',decision_function_shape='ovr')
    elif model=='trees':
        model=ExtraTreesClassifier(n_estimators=64,max_features=.7,min_samples_leaf=1,random_state=41,n_jobs=1)
    else:raise ValueError(model)
    model.fit(x,yt)
    return model.predict_proba(xt) if hasattr(model,'predict_proba') else model.decision_function(xt)


def run():
    with (HERE/'cache'/'signals.pkl').open('rb') as f:subjects=pickle.load(f)
    subject_names=list(subjects)
    features={}; specifications=[]
    for subject,data in subjects.items():
        trials=data['trials']
        current={
            'v1_emg':np.vstack([t['original']['features'][1] for t in trials]),
            'v1_belt':np.vstack([t['original']['features'][0] for t in trials]),
        }
        bank_names=[n for n in trials[0]['banks'] if not n.startswith('rms_band')]
        for bank in bank_names:
            for kind in ['shape16','shape32','events','shape_events','summary']:
                name=f'emg/{bank}/{kind}'
                current[name]=np.vstack([vector(t['time'],t['banks'][bank],kind) for t in trials])
        for kind in ['shape16','events','shape_events']:
            current[f'emg/multiband/{kind}']=np.vstack([
                np.concatenate([vector(t['time'],t['banks'][bank],kind)
                    for bank in ['rms_band_20_80','rms_band_80_200','rms_band_200_450']]) for t in trials])
        for kind in ['events','shape_events']:
            current['belt/'+kind]=np.vstack([vector(t['time'],t['belt']-min(t['belt']),kind) for t in trials])
        features[subject]=current
    feature_names=list(features[subject_names[0]])
    # Feature/model candidates are recorded before looking at their held-out scores.
    for name in feature_names:
        models=MODEL_NAMES+(['trees'] if name.endswith(('events','summary')) else [])
        for model in models:specifications.append(dict(feature=name,model=model))
    (HERE/'candidate_manifest.json').write_text(json.dumps(specifications,indent=2))
    n=len(specifications);count=len(subject_names)
    # Full class score vectors support later, training-only sensor fusion.
    outer=np.empty((n,count,24,8),np.float32)
    inner=np.zeros((n,count,3),np.int16)
    labels=np.array([[WORDS.index(t['word']) for t in subjects[s]['trials']] for s in subject_names])
    groups=np.array([[t['round'] for t in subjects[s]['trials']] for s in subject_names])
    begin=time.monotonic()
    for c,spec in enumerate(specifications):
        for si,subject in enumerate(subject_names):
            X=features[subject][spec['feature']];y=labels[si];g=groups[si]
            for held in (1,2,3):
                train=np.flatnonzero(g!=held);test=np.flatnonzero(g==held)
                outer[c,si,test]=fit_scores(X,y,train,test,spec['model'])
                for validation in (q for q in (1,2,3) if q!=held):
                    it=np.flatnonzero((g!=held)&(g!=validation));iv=np.flatnonzero(g==validation)
                    p=fit_scores(X,y,it,iv,spec['model']).argmax(1)
                    inner[c,si,held-1]+=int((p==y[iv]).sum())
        if c%40==0 or c==n-1:
            print(f'Candidate {c+1}/{n}; {time.monotonic()-begin:.1f}s',flush=True)
    np.savez_compressed(HERE/'cache'/'candidate_scores.npz',outer=outer,inner=inner,labels=labels,groups=groups)
    with (HERE/'cache'/'feature_matrices.pkl').open('wb') as f:pickle.dump(features,f)
    (HERE/'subject_order.json').write_text(json.dumps(subject_names,indent=2))
    correct=(outer.argmax(3)==labels[None,:,:]).sum(2)
    rows=[]
    for c,spec in enumerate(specifications):
        for si,subject in enumerate(subject_names):
            rows.append(dict(candidate=c,subject=subject,**spec,correct=int(correct[c,si]),n=24))
    pd.DataFrame(rows).to_csv(HERE/'candidate_scores.csv',index=False)
    summarize(specifications,subjects,outer,inner,labels,groups)


def summarize(specifications,subjects,outer,inner,labels,groups):
    rows=[];selection=[]
    specs=pd.DataFrame(specifications)
    for family,mask in [
        ('EMG',specs.feature.str.startswith('emg/') | (specs.feature=='v1_emg')),
        ('Belt',specs.feature.str.startswith('belt/') | (specs.feature=='v1_belt'))]:
        ids=np.flatnonzero(mask)
        # Strictly nested within-person tuning over all declared feature/model options.
        for si,subject in enumerate(subjects):
            for held in (1,2,3):
                chosen=ids[np.argmax(inner[ids,si,held-1])]
                test=np.flatnonzero(groups[si]==held)
                guesses=outer[chosen,si,test].argmax(1)
                selection.append(dict(procedure='within_subject_nested',family=family,subject=subject,
                    test_round=held,candidate=int(chosen),**specifications[chosen]))
                for i,guess in zip(test,guesses):
                    rows.append(dict(procedure='within_subject_nested',family=family,subject=subject,
                        round=held,position=subjects[subject]['trials'][i]['position'],
                        actual=WORDS[labels[si,i]],predicted=WORDS[guess],correct=bool(guess==labels[si,i])))
            # Choose pipeline on six OTHER people; fit on the target person's other rounds.
            other=[k for k in range(len(subjects)) if k!=si]
            scores=(outer[ids][:,other].argmax(3)==labels[None,other,:]).sum((1,2))
            chosen=ids[int(np.argmax(scores))]
            selection.append(dict(procedure='other_subject_pipeline_selection',family=family,subject=subject,
                test_round='all',candidate=int(chosen),**specifications[chosen]))
            for i,guess in enumerate(outer[chosen,si].argmax(1)):
                trial=subjects[subject]['trials'][i]
                rows.append(dict(procedure='other_subject_pipeline_selection',family=family,subject=subject,
                    round=trial['round'],position=trial['position'],actual=WORDS[labels[si,i]],
                    predicted=WORDS[guess],correct=bool(guess==labels[si,i])))
    pred=pd.DataFrame(rows)
    pred.to_csv(HERE/'v2_predictions_initial.csv',index=False)
    pd.DataFrame(selection).to_csv(HERE/'v2_selection_initial.csv',index=False)
    summary=pred.groupby(['procedure','family','subject']).correct.agg(['sum','size'])
    summary['accuracy_percent']=100*summary['sum']/summary['size']
    summary.to_csv(HERE/'v2_scores_initial.csv')
    print(summary.to_string(),flush=True)
    print('TOTALS',pred.groupby(['procedure','family']).correct.agg(['sum','size']).to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
