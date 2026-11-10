"""One raw-data processing path for all V4 modes. Original CSV files stay intact."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy import signal,ndimage

SUBJECTS=['P002','P003','P004','P005','P006__final_','P007','P008__fin_']


def causal(x,fs,cutoff,kind='bandpass',order=4):
    sos=signal.butter(order,cutoff,btype=kind,fs=fs,output='sos')
    return signal.sosfilt(sos,x,zi=signal.sosfilt_zi(sos)*x[0])[0]


def downsample(x,step):
    n=len(x)//step
    return x[:n*step].reshape((n,step)+x.shape[1:]).mean(1)


def emg_vector(t,y):
    duration=max(float(t[-1]-t[0]),1e-6);phase=t/duration
    normalized=(y-y.mean())/(y.std()+1e-8)
    positive=np.maximum(y-np.percentile(y,10),0);weight=positive/(positive.sum()+1e-8)
    edges=np.linspace(0,len(y),7,dtype=int)
    stats=np.r_[np.log1p(np.percentile(y,[5,25,50,75,95])),np.log1p(y.std()),
        np.sum(weight*phase),np.sum(weight*(phase-np.sum(weight*phase))**2),
        [positive[a:b].sum()/(positive.sum()+1e-8) for a,b in zip(edges[:-1],edges[1:])]]
    return np.r_[np.interp(np.linspace(0,1,32),phase,normalized),stats]


def read_recording(folder,tail_seconds=0.):
    folder=Path(folder);meta=json.loads((folder/'session.json').read_text())
    frame=pd.read_csv(folder/'samples.csv',low_memory=False)
    times=frame.source_time_s.to_numpy(float)
    if tail_seconds:
        # Extend into the following recorded rest only, never into word preview.
        original=sorted(meta['ranges'],key=lambda r:r['start_source_s'])
        for window in original:
            if window.get('phase')!='word':continue
            end=window['end_source_s']
            rest=next((r for r in original if r.get('phase')=='rest' and abs(r['start_source_s']-end)<.02),None)
            if rest is not None:window['end_source_s']=min(end+tail_seconds,rest['end_source_s'],float(times[-1]))
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Invalid timestamps')
    fs=(len(times)-1)/(times[-1]-times[0])
    if np.diff(times).max()>.01:
        rates=[]
        for group in [1,2,3]:
            windows=[r for r in meta['ranges'] if r.get('round')==group]
            t=times[(times>=min(r['start_source_s'] for r in windows))&(times<max(r['end_source_s'] for r in windows))]
            if np.diff(t).max()>.05:raise ValueError('Acquisition gap inside an analysis round')
            rates.append((len(t)-1)/(t[-1]-t[0]))
        fs=float(np.median(rates))
    rows=[]
    for group in [1,2,3]:
        ranges=[r for r in meta['ranges'] if r.get('round')==group]
        a=frame[(frame.source_time_s>=min(r['start_source_s'] for r in ranges))&
                (frame.source_time_s<max(r['end_source_s'] for r in ranges))]
        t=a.source_time_s.to_numpy();belt=a.resp_belt.to_numpy(float);emg=a.emg.to_numpy(float)
        low=causal(belt,fs,5,'lowpass',3);high=causal(low,fs,.03,'highpass',2)
        width=max(1,round(fs*.05));derivative=signal.lfilter(np.ones(width)/width,[1.],np.r_[0,np.diff(low)]*fs)
        step20=round(fs/20);n=len(t)//step20;bt20=t[step20-1:n*step20:step20]
        B=downsample(np.column_stack([high,derivative]),step20)
        # Extra EMG band used by the breath-category component, matching V3.
        cleaned=emg.copy()
        for frequency in range(60,451,60):
            b,c=signal.iirnotch(frequency,30,fs=fs)
            cleaned=signal.lfilter(b,c,cleaned,zi=signal.lfilter_zi(b,c)*cleaned[0])[0]
        bp=causal(cleaned,fs,[80,450]);width=round(fs*.25);weights=np.ones(width)/width
        env=np.sqrt(np.maximum(signal.lfilter(weights,[1.],bp*bp,
            zi=signal.lfilter_zi(weights,[1.])*bp[0]**2)[0],0))
        step=round(fs/50);n=len(t)//step;bt=t[step-1:n*step:step];env=downsample(env,step)
        for window in [r for r in ranges if r.get('phase')=='word']:
            start,end=window['start_source_s'],window['end_source_s']
            mask=(bt>=start)&(bt<end);trial_time=bt[mask]-start
            mask20=(bt20>=start)&(bt20<end);phase=(bt20[mask20]-start)/(end-start)
            v=B[mask20];shape=(v-v.mean(0))/(v.std(0)+1e-8)
            s32=np.column_stack([np.interp(np.linspace(0,1,32),phase,shape[:,j]) for j in range(2)])/np.sqrt(2)
            s96=np.column_stack([np.interp(np.linspace(0,1,96),np.linspace(0,1,32),s32[:,j]) for j in range(2)])
            word_mask=(t>=start)&(t<end);raw=emg[word_mask];local_time=t[word_mask]-start
            if len(raw)<2 or end-t[word_mask][-1]>.05:raise ValueError('Incomplete word window')
            bp_word=causal(raw,fs,[20,450]);n=len(raw)//step;local_bt=local_time[step-1:n*step:step]
            block=np.median(np.abs(bp_word[:n*step]).reshape(n,step),axis=1)/.6745
            banks={};vectors=[]
            for width in [13,25,51]:
                y=ndimage.median_filter(block,size=width,mode='nearest')
                y=ndimage.gaussian_filter1d(y,sigma=3,mode='nearest')
                y=np.interp(trial_time,local_bt,y);banks[f'median_abs_{width}']=y;vectors.append(emg_vector(trial_time,y))
            y=ndimage.uniform_filter1d(env[mask],size=5,mode='nearest')
            base=ndimage.percentile_filter(y,percentile=20,size=251,mode='nearest')
            banks['rms80_250_notch_baseline']=np.maximum(y-base,0)
            raw_belt=belt[word_mask]
            raw_low=causal(raw_belt,fs,3,'lowpass',3)
            belt_low=np.interp(trial_time,local_bt,downsample(raw_low,step))
            # Best exploratory EMG waveform component, kept separate from ridge.
            y=banks['median_abs_51'];y=np.log1p(np.maximum(y-np.percentile(y,10),0))
            y=ndimage.gaussian_filter1d(y,sigma=5,mode='nearest');y=(y-y.mean())/(y.std()+1e-8)
            e96=np.interp(np.linspace(0,1,96),trial_time/(end-start),y)
            d=np.gradient(e96);d=(d-d.mean())/(d.std()+1e-8)
            elastic=np.column_stack([e96,.5*d])
            signal_data=dict(time=trial_time,duration=end-start,banks=banks,belt_rawlow=belt_low,
                belt20_phase=phase.copy(),belt20_shape=shape.copy()/np.sqrt(2),
                belt_sequence=s96,emg_vectors=vectors,emg_sequence=elastic,
                quality=dict(upper_plateau_fraction=float(np.mean((raw_belt>=13580)&(raw_belt<=13632))),
                             lower_floor_fraction=float(np.mean((raw_belt>=250)&(raw_belt<=290)))))
            rows.append(dict(round=group,position=window['position'],word=window['word'],signal=signal_data))
    if len(rows)!=24:raise ValueError('Expected 24 complete word windows')
    return dict(rows=rows,codebook=meta['templates'],fs=fs,folder=str(folder))
