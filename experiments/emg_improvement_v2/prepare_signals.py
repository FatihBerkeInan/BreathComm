"""Preserve V1 and prepare sensor-only EMG/belt feature banks for V2 research."""
from pathlib import Path
import hashlib
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import signal, ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'new_recordings_20261103'))
import run_models as baseline


def causal(x, fs, cut, kind='bandpass', order=4):
    sos = signal.butter(order, cut, btype=kind, fs=fs, output='sos')
    return signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos)*x[0])[0]


def notch(x, fs):
    for frequency in range(60, 451, 60):
        b, a = signal.iirnotch(frequency, 30, fs=fs)
        x = signal.lfilter(b, a, x, zi=signal.lfilter_zi(b, a)*x[0])[0]
    return x


def mean(x, fs, seconds):
    n = max(1, round(fs*seconds))
    # Initial extension avoids the artificial zero-padding envelope rise.
    return signal.lfilter(np.ones(n)/n, [1.], x, zi=signal.lfilter_zi(np.ones(n)/n, [1.])*x[0])[0]


def downsample(x, step):
    n = len(x)//step
    return x[:n*step].reshape((n, step)+x.shape[1:]).mean(axis=1)


def prepare():
    audit = pd.read_csv(HERE / 'baseline_v1' / 'recording_audit.csv')
    eligible = audit[audit.eligible & ~audit.legacy_identical_copy]
    subjects, quality, hashes = {}, [], []
    for row in eligible.to_dict('records'):
        folder = ROOT / 'word_rounds_data_new' / 'word_rounds_data' / row['recording']
        with (folder/'samples.csv').open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != row['samples_sha256']:
            raise ValueError(f'Data changed since V1: {folder}')
        hashes.append(dict(recording=row['recording'], sha256=digest))
        df = pd.read_csv(folder/'samples.csv', low_memory=False)
        meta = json.loads((folder/'session.json').read_text())
        fs = row['fs_hz']; step = round(fs/50)
        original_trials = baseline.extract_trials(df, meta, fs)
        trials = []
        for group in (1, 2, 3):
            ranges = [r for r in meta['ranges'] if r.get('round') == group]
            start = min(r['start_source_s'] for r in ranges)
            end = max(r['end_source_s'] for r in ranges)
            frame = df[(df.source_time_s >= start) & (df.source_time_s < end)]
            t = frame.source_time_s.to_numpy(); raw = frame.emg.to_numpy(float)
            step20 = round(fs/20)
            f, power = signal.welch(raw-raw.mean(), fs, nperseg=round(fs*4))
            def fraction(low, high):
                return float(power[(f >= low) & (f < high)].sum()/power.sum())
            quality.append(dict(subject=row['subject_folder'], round=group,
                power_0_20=fraction(0,20), power_20_450=fraction(20,450),
                power_59_61=fraction(59,61), power_49_51=fraction(49,51),
                dominant_hz=float(f[1:][np.argmax(power[1:])]),
                emg_min=float(raw.min()), emg_max=float(raw.max())))
            bp20 = causal(raw,fs,[20,450]); cleaned = notch(raw,fs)
            bp40 = causal(cleaned,fs,[40,450]); bp80 = causal(cleaned,fs,[80,450])
            bpn = causal(cleaned,fs,[20,450])
            rms20 = np.sqrt(np.maximum(mean(bpn*bpn,fs,.25),0))
            low_ecg = causal(raw,fs,[8,35],order=3)
            detector = np.abs(low_ecg)
            med = np.median(detector); mad = np.median(np.abs(detector-med))
            peaks,_ = signal.find_peaks(detector, height=med+6*mad, distance=round(.3*fs),
                                         prominence=3*mad)
            gated = rms20.copy()
            gate_mask = np.zeros(len(raw),bool)
            for peak in peaks:
                gate_mask[max(0,peak-round(.05*fs)):min(len(raw),peak+round(.08*fs))] = True
            good = np.flatnonzero(~gate_mask)
            if len(good) > 2:
                gated[gate_mask] = np.interp(np.flatnonzero(gate_mask),good,rms20[good])
            series = {
                'rms20_100':np.sqrt(np.maximum(mean(bp20*bp20,fs,.1),0)),
                'rms20_250_notch':rms20,
                'rms40_250_notch':np.sqrt(np.maximum(mean(bp40*bp40,fs,.25),0)),
                'rms80_250_notch':np.sqrt(np.maximum(mean(bp80*bp80,fs,.25),0)),
                'arv40_250_notch':mean(np.abs(bp40),fs,.25),
                'rms20_500_notch':np.sqrt(np.maximum(mean(bpn*bpn,fs,.5),0)),
                'gated_rms20_250':gated,
            }
            # Multi-band channels preserve amplitude as well as relative recruitment.
            for low,high in [(20,80),(80,200),(200,450)]:
                b = causal(cleaned,fs,[low,high],order=3)
                series[f'rms_band_{low}_{high}'] = np.sqrt(np.maximum(mean(b*b,fs,.25),0))
            n=len(t)//step;bt=t[step-1:n*step:step]
            banks={k:downsample(v,step) for k,v in series.items()}
            belt=frame.resp_belt.to_numpy(float)
            belt_low=causal(belt,fs,3,'lowpass',3)
            belt_high=causal(belt_low,fs,.03,'highpass',2)
            belt50=downsample(belt_high,step)
            derivative50=np.gradient(belt50,bt)
            spiro50=downsample(frame.spiro_signal.to_numpy(float),step)
            # Held-out labels/templates are never used to form these measured traces.
            for window in ranges:
                if window.get('phase')!='word':continue
                mask=(bt>=window['start_source_s'])&(bt<window['end_source_s'])
                old=next(x for x in original_trials if x['round']==group and x['position']==window['position'])
                # Centered smoothing/baseline estimation is confined to the observed
                # word window. No samples from the next word enter its features.
                trial_banks={}
                for name,values in banks.items():
                    local=ndimage.uniform_filter1d(values[mask],size=5,mode='nearest')
                    base=ndimage.percentile_filter(local,percentile=20,size=251,mode='nearest')
                    trial_banks[name]=local
                    trial_banks[name+'_baseline']=np.maximum(local-base,0)
                trial=dict(subject=row['subject_folder'],round=group,position=window['position'],
                    word=window['word'],template_id=window['template_id'],
                    duration=window['end_source_s']-window['start_source_s'],
                    time=bt[mask]-window['start_source_s'],
                    banks=trial_banks,
                    belt=belt50[mask],belt_derivative=derivative50[mask],
                    spiro_diagnostic_only=spiro50[mask],
                    original=old,
                    # Template labels below are for diagnostics and training semantics only.
                    template=meta['templates'][window['word']])
                trials.append(trial)
        subjects[row['subject_folder']]=dict(trials=trials,meta=meta,fs=fs)
        print('Prepared',row['subject_folder'],len(trials),flush=True)
        # Representative full-round visual: all eight words, full-resolution raw EMG.
        first=[w for w in trials if w['round']==1]
        fig,axes=plt.subplots(4,1,figsize=(16,10),sharex=True)
        ranges=[r for r in meta['ranges'] if r.get('round')==1]
        origin=min(r['start_source_s'] for r in ranges)
        for trial in first:
            w=next(r for r in ranges if r.get('phase')=='word' and r['position']==trial['position'])
            a=df[(df.source_time_s>=w['start_source_s'])&(df.source_time_s<w['end_source_s'])]
            tx=a.source_time_s.to_numpy()-origin
            target=a.target.fillna(0).to_numpy();target=target/(target.max()+1e-8)
            for ax in axes:
                ax.fill_between(tx,0,target*.85,transform=ax.get_xaxis_transform(),alpha=.15,color='gray')
            axes[0].plot(tx,a.emg,lw=.4,color='purple')
            times=trial['time']+w['start_source_s']-origin
            for ax,name in zip(axes[1:3],['rms20_100','rms40_250_notch']):
                ax.plot(times,trial['banks'][name],lw=.9)
            axes[3].plot(times,trial['belt'],color='green',lw=.9)
            axes[0].text(tx.mean(),.99,trial['word'],rotation=90,fontsize=8,ha='center',va='top',transform=axes[0].get_xaxis_transform())
        for ax,label in zip(axes,['Raw EMG (ADC)','20 Hz / 100 ms RMS','40 Hz + notches / 250 ms RMS','Belt (diagnostic)']):
            ax.set_ylabel(label);ax.grid(alpha=.15)
        axes[-1].set_xlabel('Seconds from round start')
        fig.suptitle(row['subject_folder']+': round 1; gray = recorded template (relative height)')
        fig.tight_layout();fig.savefig(HERE/'figures'/f'{row["subject_folder"]}_inspection.png',dpi=110);plt.close(fig)
    pd.DataFrame(quality).to_csv(HERE/'signal_quality.csv',index=False)
    (HERE/'data_hashes.json').write_text(json.dumps(hashes,indent=2))
    with (HERE/'cache'/'signals.pkl').open('wb') as stream:pickle.dump(subjects,stream)


if __name__=='__main__':prepare()
