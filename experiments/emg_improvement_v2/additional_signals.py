"""Cardiac-template subtraction and robust envelopes, isolated within each word."""
from pathlib import Path
import pickle,json
import numpy as np,pandas as pd
from scipy import signal,ndimage
from prepare_signals import causal,mean,downsample

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def clean_ecg(raw,fs):
    bp=causal(raw,fs,[20,450])
    low=signal.sosfiltfilt(signal.butter(3,[8,35],btype='bandpass',fs=fs,output='sos'),raw)
    detector=np.abs(low);med=np.median(detector);mad=np.median(np.abs(detector-med))
    peaks,_=signal.find_peaks(detector,height=med+4*mad,prominence=3*mad,distance=round(.35*fs))
    before,after=round(.08*fs),round(.12*fs)
    peaks=np.array([p for p in peaks if p>=before and p+after<len(bp)])
    cleaned=bp.copy()
    if len(peaks)>=4:
        beats=np.vstack([bp[p-before:p+after] for p in peaks])
        template=np.median(beats,axis=0)
        taper=signal.windows.tukey(len(template),alpha=.25)
        template*=taper
        for p in peaks:cleaned[p-before:p+after]-=template
    return cleaned,len(peaks)


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'));quality=[]
    audit=pd.read_csv(HERE/'baseline_v1/recording_audit.csv')
    for subject,data in subjects.items():
        row=audit[audit.subject_folder==subject].iloc[0]
        folder=ROOT/'word_rounds_data_new/word_rounds_data'/row.recording
        df=pd.read_csv(folder/'samples.csv',low_memory=False);meta=data['meta'];fs=data['fs']
        for tr in data['trials']:
            w=next(r for r in meta['ranges'] if r.get('phase')=='word' and r['round']==tr['round'] and r['position']==tr['position'])
            a=df[(df.source_time_s>=w['start_source_s'])&(df.source_time_s<w['end_source_s'])]
            raw=a.emg.to_numpy(float);times=a.source_time_s.to_numpy()-w['start_source_s']
            step=round(fs/50);n=len(raw)//step
            bt=times[step-1:n*step:step]
            bp=causal(raw,fs,[20,450]);cleaned,count=clean_ecg(raw,fs)
            for name,signal_values in [('ecgsub_rms250',np.sqrt(np.maximum(mean(cleaned**2,fs,.25),0))),
                                       ('ecgsub_arv250',mean(np.abs(cleaned),fs,.25))]:
                values=downsample(signal_values,step)
                tr['banks'][name]=np.interp(tr['time'],bt,values)
            # Block medians followed by a median window suppress sparse QRS-like peaks.
            absolute=np.abs(bp[:n*step]).reshape(n,step)
            robust=np.median(absolute,axis=1)/.6745
            for width in [13,25,51]:
                values=ndimage.median_filter(robust,size=width,mode='nearest')
                values=ndimage.gaussian_filter1d(values,sigma=3,mode='nearest')
                tr['banks'][f'median_abs_{width}']=np.interp(tr['time'],bt,values)
            low=causal(a.resp_belt.to_numpy(float),fs,3,'lowpass',3)
            tr['belt_rawlow']=np.interp(tr['time'],bt,downsample(low,step))
            # Low-frequency EMG-channel movement is evaluated separately from muscle EMG.
            emg_low=causal(raw,fs,5,'lowpass',3)
            tr['emg_motion']=np.interp(tr['time'],bt,downsample(emg_low,step))
            quality.append(dict(subject=subject,round=tr['round'],word=tr['word'],
                qrs_candidates=count,raw_band_rms=float(np.sqrt(np.mean(bp**2))),
                cleaned_band_rms=float(np.sqrt(np.mean(cleaned**2)))))
        print('Additional envelopes',subject,flush=True)
    pd.DataFrame(quality).to_csv(HERE/'cardiac_subtraction_quality.csv',index=False)
    with (HERE/'cache/signals.pkl').open('wb') as f:pickle.dump(subjects,f)


if __name__=='__main__':run()
