"""Append lower-latency causal belt filters; never fit native ML models."""
from pathlib import Path
import argparse,json,base64
import offline_guard
import numpy as np,pandas as pd,joblib
from pipeline import causal,mean

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def run(subject,group):
    original=joblib.load(HERE/'cache'/f'{subject}.joblib');fast_path=HERE/'cache'/f'{subject}_fast.joblib'
    if fast_path.exists():fast=joblib.load(fast_path)
    else:
        folder=Path(original['folder']);frame=pd.read_csv(folder/'samples.csv',usecols=['source_time_s','resp_belt']);fs=original['fs'];step=round(fs/20);fast=[]
        for r in original['rounds']:
            ranges=[w for w in original['metadata']['ranges'] if w.get('round')==r['round']];a=frame[(frame.source_time_s>=min(w['start_source_s'] for w in ranges))&(frame.source_time_s<max(w['end_source_s'] for w in ranges))];b=a.resp_belt.to_numpy(float);n=len(b)//step;columns=[]
            for cutoff in [10,20]:
                low=causal(b,fs,cutoff,'lowpass',1);d=mean(np.r_[0,np.diff(low)]*fs,round(fs*.02));columns.extend([low,d,np.maximum(d,0),np.minimum(d,0)])
            x=np.column_stack(columns);x=x[:n*step].reshape(n,step,8).mean(1);keep=np.arange(n)>=round(4*fs/step);fast.append(x[keep])
        joblib.dump(fast,fast_path)
    r=original['rounds'][group-1];X=np.column_stack([r['old']['belt'],r['rich']['belt'][:,:22],fast[group-1]])
    def encode(x,dtype='<f4'):return base64.b64encode(np.asarray(x,dtype=dtype).tobytes()).decode('ascii')
    print(json.dumps(dict(subject=subject,round=group,n=len(X),p=X.shape[1],x=encode(X),y=encode(r['y'],'<f8'),t=encode(r['t'],'<f8'),word=r['word'].astype(int).tolist(),old_baseline=None),separators=(',',':')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);p.add_argument('--round',required=True,type=int);a=p.parse_args();run(a.subject,a.round)
