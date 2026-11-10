"""Isolated offline experiment. No app, firmware, or production model changes.
Known word windows; nested whole-round validation; belt input only.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy import signal,stats
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'analysis_p001'))
from point_count_analysis import load_trials,dtw,WORDS
OUT=Path(__file__).resolve().parent
MODELS=('centroid','ridge_10','dtw','ridge_0.1','ridge_1000','1nn')

def landmarks(trial,scale):
    t=trial['phase']*trial['duration']
    y=trial['values'][:,0]
    # Completed known word windows: zero-phase smoothing is offline, not live.
    sos=signal.butter(3,1.,fs=20.,btype='lowpass',output='sos')
    smooth=signal.sosfiltfilt(sos,y)
    smooth=signal.savgol_filter(smooth,9,2)
    peaks,pr=signal.find_peaks(smooth,prominence=max(.10*np.ptp(smooth),1e-6),distance=16)
    detected=len(peaks)
    peaks=np.sort(peaks[np.argsort(pr['prominences'])[-3:]])
    events=[];names=[];features=[]
    def add(n,v): names.append(n);features.append(float(v))
    for j,p in enumerate(peaks):
        left=(peaks[j-1]+np.argmin(smooth[peaks[j-1]:p+1])) if j else np.argmin(smooth[:p+1])
        right=(p+np.argmin(smooth[p:peaks[j+1]+1])) if j+1<len(peaks) else p+np.argmin(smooth[p:])
        if left>=p or right<=p: continue
        on=left+np.flatnonzero(smooth[left:p+1]>=smooth[left]+.20*(smooth[p]-smooth[left]))[0]
        off=p+np.flatnonzero(smooth[p:right+1]<=smooth[right]+.20*(smooth[p]-smooth[right]))[0]
        base=np.interp(t[p],[t[left],t[right]],[smooth[left],smooth[right]])
        events.append(dict(on=int(on),peak=int(p),off=int(off),start_s=float(t[on]),peak_s=float(t[p]),end_s=float(t[off]),amplitude=float((smooth[p]-base)/scale),start_level=float((smooth[on]-base)/scale),peak_level=float((smooth[p]-base)/scale),end_level=float((smooth[off]-base)/scale)))
    add('detected_peak_count',detected)
    for j in range(3):
        ev=events[j] if j<len(events) else None
        vals=([1,ev['start_s'],ev['peak_s'],ev['end_s'],ev['start_level'],ev['peak_level'],ev['end_level'],ev['peak_s']-ev['start_s'],ev['end_s']-ev['peak_s'],ev['end_s']-ev['start_s']] if ev else [0]*10)
        for n,v in zip(('present','start_s','peak_s','end_s','start_level','peak_height','end_level','rise_s','fall_s','duration_s'),vals):add(f'breath{j+1}_{n}',v)
    for j in range(2):
        if j+1<len(events):
            a,b=events[j:j+2];vals=[b['start_s']-a['end_s'],b['peak_s']-a['peak_s'],b['amplitude']/max(a['amplitude'],1e-6)]
        else: vals=[0]*3
        for n,v in zip(('inactive_gap_s','peak_interval_s','amplitude_ratio'),vals):add(f'pair{j+1}_{n}',v)
    return np.array(features),names,events,t,smooth

def run(session):
    out=OUT/session.name;out.mkdir(exist_ok=True)
    trials,fs=load_trials(session)
    meta=json.loads((session/'session.json').read_text())
    ranges=[r for r in meta['ranges'] if r['phase']=='word']
    for tr,r in zip(trials,ranges): tr['duration']=r['end_source_s']-r['start_source_s']
    calibration=next(r for r in meta['ranges'] if r['phase']=='calibration')
    raw=pd.read_csv(session/'samples.csv',usecols=['source_time_s','resp_belt'])
    cb=raw[(raw.source_time_s>=calibration['start_source_s'])&(raw.source_time_s<calibration['end_source_s'])].resp_belt
    scale=max(float(cb.quantile(.95)-cb.quantile(.05)),1e-8)
    values=[landmarks(tr,scale) for tr in trials]
    original=np.vstack([tr['features'][32] for tr in trials]);mount=np.vstack([v[0] for v in values])
    groups=np.array([tr['round'] for tr in trials]); y=np.array([WORDS.index(tr['word']) for tr in trials]);n=len(y)
    distance=np.zeros((n,n))
    for i in range(n):
        for j in range(i):distance[i,j]=distance[j,i]=dtw(trials[i]['series'][32],trials[j]['series'][32])
    cache={}
    def predict(train,test,mode,model,w):
        key=(tuple(train),tuple(test),mode,model,w)
        if key in cache:return cache[key]
        a=StandardScaler().fit(original[train]);b=StandardScaler().fit(mount[train])
        ox,ot=a.transform(original[train]),a.transform(original[test])
        mx,mt=b.transform(mount[train]),b.transform(mount[test])
        if mode=='current': x,xt=ox,ot
        elif mode=='landmarks':x,xt=mx,mt
        else:
            factor=w*np.sqrt(original.shape[1]/mount.shape[1]); x=np.c_[ox,mx*factor];xt=np.c_[ot,mt*factor]
        if model=='dtw':
            dist=distance[np.ix_(test,train)].copy()
            if mode=='augmented':dist+=w*w*np.mean((mt[:,None,:]-mx[None,:,:])**2,axis=2)
            elif mode=='landmarks':dist=np.mean((mt[:,None,:]-mx[None,:,:])**2,axis=2)
            p=y[train[np.argmin(dist,axis=1)]]
        elif model=='centroid':
            centers=np.vstack([x[y[train]==i].mean(0) for i in range(8)])
            p=np.argmin(((xt[:,None,:]-centers[None,:,:])**2).sum(2),axis=1)
        elif model=='1nn':p=y[train[np.argmin(((xt[:,None,:]-x[None,:,:])**2).sum(2),axis=1)]]
        else:
            alpha=float(model.split('_')[1]); op=np.linalg.solve(x@x.T+alpha*np.eye(len(train)),(xt@x.T).T).T;p=(op@np.eye(8)[y[train]]).argmax(1)
        cache[key]=p;return p
    rows=[];folds=[];predictions={}
    for mode in ('current','landmarks','augmented'):
        candidates=[(m,w) for w in ((.25,1.,4.) if mode=='augmented' else (1.,)) for m in MODELS]
        oof=np.full(n,-1)
        for held in (1,2,3):
            train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
            scores=[]
            for model,w in candidates:
                score=0
                for inner in sorted(set(groups[train])):
                    it=train[groups[train]!=inner];iv=train[groups[train]==inner]
                    score+=int((predict(it,iv,mode,model,w)==y[iv]).sum())
                scores.append(score)
            chosen=int(np.argmax(scores));model,w=candidates[chosen];p=predict(train,test,mode,model,w);oof[test]=p
            folds.append(dict(method=mode,held_round=held,classifier=model,landmark_weight=w,inner_correct=scores[chosen],correct=int((p==y[test]).sum()),n=len(test)))
        predictions[mode]=oof
        rows.append(dict(method=mode,correct=int((oof==y).sum()),n=n,accuracy_percent=float(100*np.mean(oof==y))))
    expected=session/'analysis_ml/word_trial_predictions.csv'
    reproduced=None
    if expected.exists():
        e=pd.read_csv(expected);e=e[e.inputs=='Respiratory belt'];reproduced=all(WORDS[p]==q for p,q in zip(predictions['current'],e.predicted))
        if not reproduced:raise AssertionError('Original predictions not reproduced!')
    current=predictions['current']==y;aug=predictions['augmented']==y
    fixed=int((~current&aug).sum());broken=int((current&~aug).sum());disc=fixed+broken
    paired_p=float(stats.binomtest(fixed,disc,.5).pvalue) if disc else 1.
    records=[]
    for i,tr in enumerate(trials):
        row=dict(round=tr['round'],position=tr['position'],actual=tr['word'],detected_peaks=len(values[i][2]))
        for method,p in predictions.items():row[method]=WORDS[p[i]];row[method+'_correct']=bool(p[i]==y[i])
        records.append(row)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(records).to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(mount,columns=values[0][1]).assign(word=[t['word'] for t in trials],round=groups).to_csv(out/'landmark_features.csv',index=False)
    eventrows=[]
    for tr,v in zip(trials,values):
        for j,event in enumerate(v[2]):eventrows.append(dict(round=tr['round'],word=tr['word'],breath=j+1,**event))
    pd.DataFrame(eventrows).to_csv(out/'detected_events.csv',index=False)
    # All trials displayed for detection inspection, not cherry-picked examples.
    fig,axs=plt.subplots(8,3,figsize=(16,22),sharex=True)
    for i,(tr,v) in enumerate(zip(trials,values)):
        ax=axs[i%8,i//8]; features,names,events,t,smooth=v
        ax.plot(t,tr['values'][:,0],color='#a6b3bf',lw=.6,label='Original belt');ax.plot(t,smooth,color='#167e68',lw=1.4,label='Smoothed')
        for e in events:
            for k,col in [('on','#337bc1'),('peak','#d34c42'),('off','#a864bd')]:ax.scatter(t[e[k]],smooth[e[k]],s=20,color=col,zorder=3)
        ax.set_title(f"R{tr['round']} {tr['word']} | {len(events)} peaks",fontsize=10);ax.grid(alpha=.15)
        if i%8==7:ax.set_xlabel('Seconds from word start')
    fig.suptitle(f'{session.name}: belt mountains and detected start / peak / end',fontsize=16)
    fig.text(.06,.01,'Blue = start; red = peak; purple = end. Belt values are drift-corrected ADC counts. Detection is offline and uses known word windows.',fontsize=10)
    fig.tight_layout(rect=[0,.025,1,.98]);fig.savefig(out/'all_landmarks.png',dpi=125);plt.close(fig)
    result=dict(session=str(session),created=meta['created'],baseline_reproduced=reproduced,fs=fs,n_features_original=original.shape[1],n_features_landmarks=mount.shape[1],calibration_belt_scale=scale,results=rows,folds=folds,augmented_fixes=fixed,augmented_breaks=broken,paired_exact_p=paired_p,counts_detected=dict(pd.Series([len(v[2]) for v in values]).value_counts().astype(int)),validation='Outer whole-round holdout; inner whole-round classifier and augmentation-weight selection; all scalers training-only; known word windows; zero-phase smoothing offline; no target/spirometer/EMG input')
    result['counts_detected']={str(k):int(v) for k,v in result['counts_detected'].items()}
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(session.name, json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    with threadpool_limits(limits=1):results=[run(ROOT/'word_rounds_data/P001'/name) for name in ('Subject1','session_20261027_102422_191698')]
    summary=[dict(session=Path(r['session']).name,**x) for r in results for x in r['results']]
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
