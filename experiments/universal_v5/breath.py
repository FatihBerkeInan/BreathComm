"""V3: supervised individual breaths followed by probabilistic word decoding.

Training templates label breaths. Test detection is sensor-only; all eight known
word codes compete at prediction. Entire rounds are held out, including all their
breaths. Missing detections count as incorrect word predictions.
"""
from pathlib import Path
from itertools import combinations
import os,json,pickle,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy import signal,ndimage
from scipy.special import logsumexp,softmax
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesClassifier
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import joblib

HERE=Path(__file__).resolve().parent
WORDS=['YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM']
DEPTH={'S':0,'M':1,'D':2};LENGTH={'short':0,'normal':1,'long':2}
DEPTH_NAMES=['small','medium','large'];LENGTH_NAMES=['short','medium','long']
SENSORS=['EMG','Belt','Belt + EMG']
USE_LAG_FEATURES=False  # Evaluated separately by run_latency_ablation.py.


def candidates(trial,sensor):
    """Detect up to six possible breaths without reading templates or word labels."""
    times=trial['time'];dt=np.median(np.diff(times))
    y=trial['banks']['median_abs_25'] if sensor=='EMG' else trial['belt_rawlow']
    y=ndimage.gaussian_filter1d(y,.08/dt,mode='nearest')
    baseline=np.percentile(y,5);scale=max(np.percentile(y,95)-baseline,1e-8)
    z=(y-baseline)/scale
    peaks,info=signal.find_peaks(z,distance=max(1,round(.4/dt)),prominence=.08,
                               width=max(1,round(.12/dt)))
    if len(peaks)>6:
        selected=np.argsort(info['prominences'])[-6:]
        peaks=peaks[selected]
    peaks=np.sort(peaks)
    if not len(peaks):return []
    widths,height,left,right=signal.peak_widths(z,peaks,rel_height=.8)
    result=[]
    for j,peak in enumerate(peaks):
        a=max(0,int(np.floor(left[j])));b=min(len(z)-1,int(np.ceil(right[j])))
        if b<=a:continue
        result.append(dict(peak=float(times[peak]),onset=float(times[a]),offset=float(times[b]),
                           a=a,b=b,height=float(z[peak]),anchor_width=float(times[b]-times[a])))
    return result


def breath_features(trial,event,sensor):
    """Amplitude, area, width, shape, and signal quality for ONE measured breath."""
    a,b=event['a'],event['b'];times=trial['time'];dt=np.median(np.diff(times))
    names=['median_abs_13','median_abs_25','rms80_250_notch_baseline'] if sensor=='EMG' else ['belt_rawlow']
    if sensor=='Belt + EMG':names+=['median_abs_13','median_abs_25','rms80_250_notch_baseline']
    features=[event['anchor_width'],event['height']]
    for name in names:
        y=trial['belt_rawlow'] if name=='belt_rawlow' else trial['banks'][name]
        background=np.percentile(y,10);positive=np.maximum(y-background,0)
        values=positive[a:b+1];t=times[a:b+1]
        span=max(np.percentile(positive,95),1e-8)
        peak=float(np.max(values));area=float(np.trapz(values,t));width=max(float(t[-1]-t[0]),dt)
        maximum=int(np.argmax(values));centroid=np.sum(values*(t-t[0]))/(values.sum()+1e-8)/width
        shape=values/(peak+1e-8)
        features.extend([np.log1p(peak),np.log1p(area),width,peak/span,
            area/(span*width),float(values.std()/(peak+1e-8)),centroid,maximum/max(len(values)-1,1),
            *np.interp(np.linspace(0,1,8),np.linspace(0,1,len(shape)),shape)])
    if sensor=='Belt + EMG' and USE_LAG_FEATURES:
        envelope=trial['banks']['median_abs_25']
        neighborhood=(times>=event['onset']-.4)&(times<=event['offset']+.4)
        ix=np.flatnonzero(neighborhood)
        peak_index=ix[np.argmax(envelope[ix])]
        baseline=np.percentile(envelope,10)
        threshold=baseline+.2*(envelope[peak_index]-baseline)
        active=ix[envelope[ix]>=threshold]
        features.extend([times[peak_index]-event['peak'],
                         times[active[0]]-event['onset'],times[active[-1]]-event['offset']])
    return np.array(features)


def triplets(events):return list(combinations(range(len(events)),3))


def training_assignment(trial,events):
    """Use only TRAINING templates to associate ordered measured breaths with labels."""
    options=triplets(events)
    if not options:return None
    expected=np.array([b['start']+.5*b['inspiration_s'] for b in trial['template']['breaths']])
    def cost(option):
        measured=np.array([events[i]['peak'] for i in option]);lag=np.clip(np.median(measured-expected),-.5,1.)
        return np.mean(np.abs(measured-expected-lag))-.03*sum(events[i]['height'] for i in option)
    return min(options,key=cost)


def measured_timing(events,option):
    e=[events[i] for i in option]
    return np.array([[max(0,e[j+1]['onset']-e[j]['offset']),
                      e[j+1]['onset']-e[j]['onset'],e[j+1]['peak']-e[j]['peak']] for j in range(2)])


def expected_timing(template):
    b=template['breaths']
    return np.array([[b[j]['inactive_s'],b[j+1]['start']-b[j]['start'],
        b[j+1]['start']+.5*b[j+1]['inspiration_s']-b[j]['start']-.5*b[j]['inspiration_s']] for j in range(2)])


def classifier(X,y,kind):
    if len(set(y))==1:return dict(constant=int(y[0]))
    fit=LogisticRegression(C=.3 if kind=='logistic_regularized' else 3.,max_iter=1000,class_weight='balanced',random_state=19)
    if kind=='trees':fit=ExtraTreesClassifier(n_estimators=100,max_depth=4,min_samples_leaf=2,class_weight='balanced',random_state=19,n_jobs=1)
    fit=make_pipeline(StandardScaler(),fit);fit.fit(X,y);return fit


def probabilities(model,X):
    output=np.full((len(X),3),1e-5)
    if isinstance(model,dict):output[:,model['constant']]=1.
    else:output[:,model[-1].classes_]=model.predict_proba(X)
    return output/output.sum(1,keepdims=True)


def fit_model(trials,events,features,train,kind,sensor):
    X=[];depth=[];length=[];expected=[];observed=[]
    for i in train:
        assignment=training_assignment(trials[i],events[i])
        if assignment is None:continue
        for j,index in enumerate(assignment):
            X.append(features[i][index]);b=trials[i]['template']['breaths'][j]
            depth.append(DEPTH[b['depth']]);length.append(LENGTH[b['length']])
        expected.append(expected_timing(trials[i]['template']));observed.append(measured_timing(events[i],assignment))
    if not X:return dict(n_breaths=0,sensor=sensor)
    # Forward calibration: expected code intervals -> measured sensor intervals.
    # This avoids treating RMS threshold widths as exact physiological onsets.
    a=np.array(expected).reshape(-1,3);b=np.array(observed).reshape(-1,3)
    timing=make_pipeline(StandardScaler(),Ridge(alpha=10.));timing.fit(a,b)
    residual=b-timing.predict(a)
    sigma=np.maximum(1.4826*np.median(np.abs(residual-np.median(residual,0)),axis=0),[.25,.3,.3])
    return dict(depth=classifier(np.array(X),np.array(depth),kind),length=classifier(np.array(X),np.array(length),kind),
                timing=timing,sigma=sigma,sensor=sensor,n_breaths=len(X))


def decode(model,events,features,codebook,gap_weight):
    """Compute probabilities of ALL words, marginalizing candidate breath triplets."""
    options=triplets(events)
    if model['n_breaths']==0:return 'UNDETECTED',np.ones(8)/8,None,None,None
    if not options:return 'UNDETECTED',np.ones(8)/8,None,None,None
    pd=probabilities(model['depth'],features);pl=probabilities(model['length'],features)
    scores=np.zeros((8,len(options)))
    for word_id,word in enumerate(WORDS):
        b=codebook[word]['breaths'];timing=model['timing'].predict(expected_timing(codebook[word]))
        for oi,option in enumerate(options):
            value=0.
            for j,index in enumerate(option):
                value+=np.log(pd[index,DEPTH[b[j]['depth']]]+1e-8)+np.log(pl[index,LENGTH[b[j]['length']]]+1e-8)
            difference=(measured_timing(events,option)-timing)/model['sigma']
            # Robust likelihood prevents one poor threshold crossing dominating the code.
            timing_cost=np.sum(np.log1p(difference*difference))/2
            value-=gap_weight*timing_cost
            scores[word_id,oi]=value
    word_scores=logsumexp(scores,axis=1)-np.log(len(options))
    posterior=softmax(word_scores);chosen=int(np.argmax(posterior))
    option=options[int(np.argmax(scores[chosen]))]
    return WORDS[chosen],posterior,option,pd,pl

