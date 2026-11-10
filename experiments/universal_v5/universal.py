"""Shared cross-person pattern classifiers. No subject identity is a model input."""
import numpy as np
from scipy import ndimage, signal
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier

PATTERNS=[f'T{i:02}' for i in range(1,13)]
MODES=['belt','emg','combined']
CANDIDATES=[('wave',k) for k in ['l1_nearest','l1_mean','ridge1','ridge10','svm1','svm10']]+[('events',k) for k in ['ridge10','svm1','svm10','trees']]+[('both',k) for k in ['svm1','svm10']]


def standard(y):
    y=np.asarray(y);return (y-y.mean())/(y.std()+1e-8)


def channel_features(s,channel):
    t=s['time'];phase=(t-t[0])/(t[-1]-t[0]);dt=np.median(np.diff(t))
    y=s['belt_rawlow'] if channel=='belt' else s['banks']['median_abs_51']
    y=ndimage.gaussian_filter1d(y,.08/dt,mode='nearest')
    positive=np.maximum(y-np.percentile(y,10),0);span=max(np.percentile(positive,95),1e-8)
    z=positive/span
    curve=np.interp(np.linspace(0,1,64),phase,standard(y))
    derivative=.5*standard(np.gradient(curve))
    wave=np.r_[curve,derivative]
    peaks,props=signal.find_peaks(z,prominence=.08,distance=max(1,round(.4/dt)),width=max(1,round(.12/dt)))
    if len(peaks)>3:
        ix=np.argsort(props['prominences'])[-3:];peaks=peaks[ix]
    peaks=np.sort(peaks);events=np.zeros((3,6))
    if len(peaks):
        widths,_,left,right=signal.peak_widths(z,peaks,rel_height=.8)
        for j,p in enumerate(peaks):
            a=max(0,int(left[j]));b=min(len(z)-1,int(np.ceil(right[j])))
            events[j]=[phase[p],z[p],widths[j]/len(z),np.trapz(z[a:b+1],phase[a:b+1]),phase[a],phase[b]]
    mass=z/(z.sum()+1e-8)
    summaries=np.r_[len(peaks),np.percentile(z,[10,25,50,75,90]),np.mean(z),np.std(z),np.sum(mass*phase),
                    [np.sum(mass[(phase>=i/6)&(phase<(i+1)/6)]) for i in range(6)]]
    return wave,np.r_[events.ravel(),summaries]


def features(s,mode,representation):
    channels=['belt','emg'] if mode=='combined' else [mode]
    arrays=[]
    for ch in channels:
        wave,events=channel_features(s,ch)
        arrays.append(wave if representation=='wave' else events if representation=='events' else np.r_[wave,events])
    return np.concatenate(arrays)


class PatternModel:
    def __init__(self,mode='belt',representation='wave',kind='svm1'):
        self.mode,self.representation,self.kind=mode,representation,kind

    def fit(self,X,y):
        self.labels=np.asarray(y);self.X=np.asarray(X);self.classes_=np.unique(y)
        if self.kind.startswith('l1_'):return self
        kind=self.kind
        if kind.startswith('ridge'):clf=RidgeClassifier(alpha=float(kind[5:]),class_weight='balanced')
        elif kind.startswith('svm'):clf=SVC(C=float(kind[3:]),kernel='rbf',gamma='scale',class_weight='balanced',decision_function_shape='ovr')
        else:clf=ExtraTreesClassifier(n_estimators=150,min_samples_leaf=2,max_features=.7,class_weight='balanced',random_state=517,n_jobs=1)
        self.estimator=make_pipeline(StandardScaler(),clf);self.estimator.fit(X,y)
        return self

    def scores(self,X):
        X=np.asarray(X);out=np.full((len(X),12),-1e6)
        if self.kind.startswith('l1_'):
            distances=np.abs(X[:,None,:]-self.X[None,:,:]).mean(-1)
            value=np.column_stack([-(distances[:,self.labels==c].min(1) if self.kind=='l1_nearest' else distances[:,self.labels==c].mean(1)) for c in self.classes_])
        elif self.kind=='trees':value=self.estimator.predict_proba(X)
        else:value=self.estimator.decision_function(X)
        for j,c in enumerate(self.classes_):out[:,PATTERNS.index(c)]=value[:,j]
        return out

    def predict(self,signal_data,mapping):
        """mapping is a configured word->pattern dictionary, never an observed label."""
        score=self.scores([features(signal_data,self.mode,self.representation)])[0]
        available={v:k for k,v in mapping.items()}
        chosen=max(available,key=lambda p:score[PATTERNS.index(p)])
        return dict(word=available[chosen],pattern=chosen,pattern_scores=dict(zip(PATTERNS,score.tolist())))
