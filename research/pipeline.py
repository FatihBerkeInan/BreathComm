"""Causal sensor-only waveform regression; no word/target-template features."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy import signal
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier,ExtraTreesRegressor

MODES=['belt','emg','combined']
BASELINE=['ridge1','ridge100','ridge10000','hgb_original']
NEW=['rich_ridge','rich_hgb','rich_deeper','rich_hurdle','rich_sqrt','rich_extra']


def causal(x,fs,cutoff,kind,order=3):
    sos=signal.butter(order,cutoff,btype=kind,fs=fs,output='sos');return signal.sosfilt(sos,x,zi=signal.sosfilt_zi(sos)*x[0])[0]


def mean(x,n):return signal.lfilter(np.ones(max(1,n))/max(1,n),[1.],x,axis=0)


def history(x,lags):return np.hstack([x[np.maximum(np.arange(len(x))-lag,0)] for lag in lags])


def prepare(folder):
    folder=Path(folder);meta=json.loads((folder/'session.json').read_text());frame=pd.read_csv(folder/'samples.csv',low_memory=False)
    times=frame.source_time_s.to_numpy(float);fs=(len(times)-1)/(times[-1]-times[0])
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Invalid acquisition timestamps')
    if np.diff(times).max()>.01:
        rates=[]
        for group in [1,2,3]:
            ranges=[r for r in meta['ranges'] if r.get('round')==group];a=times[(times>=min(r['start_source_s'] for r in ranges))&(times<max(r['end_source_s'] for r in ranges))]
            if np.diff(a).max()>.05:raise ValueError('Gap inside analysis round')
            rates.append((len(a)-1)/(a[-1]-a[0]))
        fs=float(np.median(rates))
    step=round(fs/20);actual_fs=fs/step;rounds=[]
    for group in [1,2,3]:
        ranges=[r for r in meta['ranges'] if r.get('round')==group];a=frame[(frame.source_time_s>=min(r['start_source_s'] for r in ranges))&(frame.source_time_s<max(r['end_source_s'] for r in ranges))]
        t=a.source_time_s.to_numpy(float);b=a.resp_belt.to_numpy(float)
        e=a.emg.to_numpy(float) if 'emg' in a else np.zeros(len(a))
        y=a.spiro_signal.to_numpy(float) if 'spiro_signal' in a else np.zeros(len(a))
        # Original baseline feature recipe, reproduced exactly.
        low=causal(b,fs,5,'lowpass');hp=causal(low,fs,.03,'highpass',2);d=mean(np.r_[0,np.diff(low)]*fs,round(fs*.05));m=mean(hp,round(fs));var=np.maximum(mean(hp*hp,round(fs))-m*m,0)
        B=np.column_stack([low,hp,d,np.sqrt(var)]);ebp=causal(e,fs,[20,450],'bandpass',4)
        E=[np.log1p(np.sqrt(np.maximum(mean(ebp*ebp,round(fs*w)),0))) for w in [.1,.3,1.]]
        for band in [[20,80],[80,200],[200,450]]:
            x=causal(e,fs,band,'bandpass');E.append(np.log1p(np.sqrt(np.maximum(mean(x*x,round(fs*.2)),0))))
        E=np.column_stack(E);n=len(t)//step
        def bins(x):return x[:n*step].reshape((n,step)+x.shape[1:]).mean(1)
        bt=t[step-1:n*step:step];Y=bins(y);bb=bins(B);ee=bins(E)
        old_lags=np.rint(np.array([0,.1,.25,.5,.75,1,1.5,2,2.5,3])*actual_fs).astype(int)
        old={mode:history(x,old_lags) for mode,x in zip(MODES,[bb,ee,np.column_stack([bb,ee])])}
        # Rich dynamics calculated after anti-aliasing/binning to 20 Hz.
        columns=[bb[:,0],bb[:,1]];derivatives=[]
        for window in [1,3,7,15]:
            smooth=mean(bb[:,0],window);v=mean(np.r_[0,np.diff(smooth)]*actual_fs,2);derivatives.append(v);columns.extend([v,np.maximum(v,0),np.minimum(v,0)])
        columns.extend([np.r_[0,np.diff(derivatives[1])]*actual_fs,bb[:,3]])
        for width in [5,15,40]:
            avg=mean(bb[:,0],width);std=np.sqrt(np.maximum(mean(bb[:,0]**2,width)-avg**2,0));columns.extend([bb[:,0]-avg,std])
        rich_b=np.column_stack(columns)
        cleaned=e.copy()
        for frequency in range(60,451,60):
            p,q=signal.iirnotch(frequency,30,fs=fs);cleaned=signal.lfilter(p,q,cleaned,zi=signal.lfilter_zi(p,q)*cleaned[0])[0]
        rich_e=[]
        for band in [[20,450],[80,200],[200,450]]:
            filtered=causal(cleaned,fs,band,'bandpass',4)
            for width in [.1,.3]:rich_e.append(np.log1p(bins(np.sqrt(np.maximum(mean(filtered**2,round(fs*width)),0)))))
        rich_e=np.column_stack(rich_e);rich_lags=np.rint(np.array([0,.1,.25,.5,1,2])*actual_fs).astype(int)
        rich={mode:history(x,rich_lags) for mode,x in zip(MODES,[rich_b,rich_e,np.column_stack([rich_b,rich_e])])}
        keep=np.arange(n)>=max(old_lags.max(),round(4*actual_fs));word=np.zeros(n,bool)
        for r in ranges:
            if r.get('phase')=='word':word|=(bt>=r['start_source_s'])&(bt<r['end_source_s'])
        rounds.append(dict(round=group,t=bt[keep],y=Y[keep],word=word[keep],old={k:v[keep] for k,v in old.items()},rich={k:v[keep] for k,v in rich.items()},fs20=actual_fs))
    return dict(rounds=rounds,metadata=meta,fs=fs,folder=str(folder))


def booster(deeper=False):return HistGradientBoostingRegressor(max_iter=180 if deeper else 150,max_leaf_nodes=15 if deeper else 7,max_depth=4 if deeper else 3,min_samples_leaf=40,l2_regularization=20 if deeper else 10,learning_rate=.05,early_stopping=False,random_state=3)


class Regressor:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        name=self.name;self.scale=StandardScaler().fit(X);X=self.scale.transform(X)
        if name.startswith('ridge'):self.model=Ridge(alpha=float(name[5:]))
        elif name=='rich_ridge':self.model=Ridge(alpha=100.)
        elif name=='rich_extra':self.model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=30,max_features=.7,max_depth=14,n_jobs=1,random_state=3)
        else:self.model=booster(name=='rich_deeper')
        target=y
        if name=='rich_hurdle':
            self.threshold=max(1e-6,.05*np.percentile(y,95));active=y>self.threshold
            if len(np.unique(active))>1:
                self.gate=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=10,early_stopping=False,random_state=3).fit(X,active)
                self.model.fit(X[active],y[active]);return self
        if name=='rich_sqrt':target=np.sqrt(np.maximum(y,0))
        self.model.fit(X,target);return self
    def predict(self,X):
        X=self.scale.transform(X);p=np.maximum(self.model.predict(X),0)
        if self.name=='rich_sqrt':p=p*p
        if hasattr(self,'gate'):p*=self.gate.predict_proba(X)[:,1]
        return p


def view(round_data,mode,name,delay=0.):
    X=round_data['old' if name in BASELINE else 'rich'][mode]
    if not delay:return X,round_data['y'],round_data['t'],round_data['word']
    steps=round(delay*round_data['fs20']);return X[steps:],round_data['y'][:-steps],round_data['t'][:-steps],round_data['word'][:-steps]
