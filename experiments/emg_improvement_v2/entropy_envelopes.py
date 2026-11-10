"""Fixed sample entropy: a literature-supported alternative to RMS under ECG noise.

Tolerance is fixed from PRE-WORD calibration samples. Features are computed only
inside each observed word window and have no access to templates or word labels.
"""
from pathlib import Path
import pickle,json
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
from scipy import ndimage
from prepare_signals import causal

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def fixed_entropy(x,r):
    a=x[:,None];b=np.column_stack([x[:-1],x[1:]])
    n=len(a);m=len(b)
    matches1=cKDTree(a).count_neighbors(cKDTree(a),r,p=np.inf)-n
    matches2=cKDTree(b).count_neighbors(cKDTree(b),r,p=np.inf)-m
    probability1=(matches1+1)/(n*(n-1)+1)
    probability2=(matches2+1)/(m*(m-1)+1)
    return max(0.,float(-np.log(probability2/probability1)))


def run():
    subjects=pickle.load((HERE/'cache/signals.pkl').open('rb'))
    audit=pd.read_csv(HERE/'baseline_v1/recording_audit.csv');parameters=[]
    for subject,data in subjects.items():
        row=audit[audit.subject_folder==subject].iloc[0]
        df=pd.read_csv(ROOT/'word_rounds_data_new/word_rounds_data'/row.recording/'samples.csv',low_memory=False)
        fs=data['fs'];meta=data['meta']
        calibration=df[df.phase=='calibration'].emg.to_numpy(float)
        if len(calibration)<100:raise ValueError('Calibration EMG required for fixed tolerance')
        # Standard deviation is fixed before the first word, not estimated on test labels.
        calibration_sd=float(np.std(calibration))
        for trial in data['trials']:
            w=next(r for r in meta['ranges'] if r.get('phase')=='word' and r['round']==trial['round'] and r['position']==trial['position'])
            a=df[(df.source_time_s>=w['start_source_s'])&(df.source_time_s<w['end_source_s'])]
            raw=a.emg.to_numpy(float);t=a.source_time_s.to_numpy()-w['start_source_s']
            for width in [.25,.5]:
                size=round(fs*width);hop=round(fs/20)
                centers=np.arange(size//2,len(raw)-size//2,hop)
                for factor in [.2,.3]:
                    r=max(factor*calibration_sd,1.)
                    values=[fixed_entropy(raw[c-size//2:c+size//2],r) for c in centers]
                    values=ndimage.gaussian_filter1d(np.array(values),sigma=2,mode='nearest')
                    trial['banks'][f'entropy_{width}_{factor}']=np.interp(trial['time'],t[centers],values)
        parameters.append(dict(subject=subject,calibration_sd=calibration_sd))
        print('Fixed entropy',subject,flush=True)
    pd.DataFrame(parameters).to_csv(HERE/'entropy_calibration.csv',index=False)
    with (HERE/'cache/signals.pkl').open('wb') as f:pickle.dump(subjects,f)


if __name__=='__main__':run()
