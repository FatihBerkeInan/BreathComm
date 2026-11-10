"""Separate cross-subject calibration-normalization experiment; production unchanged."""
from pathlib import Path
import sys,json,copy,importlib.util
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cross',ROOT/'experiments/cross_recording_20261029/run_experiment.py');cross=importlib.util.module_from_spec(spec);spec.loader.exec_module(cross)
from point_count_analysis import load_trials,WORDS
from scipy.signal import butter,sosfilt,sosfilt_zi

def calibration_scale(session):
 meta=json.loads((session/'session.json').read_text());r=next(r for r in meta['ranges'] if r['phase']=='calibration')
 df=pd.read_csv(session/'samples.csv',usecols=['source_time_s','resp_belt']);df=df[(df.source_time_s>=r['start_source_s'])&(df.source_time_s<r['end_source_s'])]
 x=df.resp_belt.to_numpy();t=df.source_time_s.to_numpy();fs=(len(t)-1)/(t[-1]-t[0]);sos=butter(3,5,fs=fs,output='sos');low=sosfilt(sos,x,zi=sosfilt_zi(sos)*x[0])[0]
 # Exclude first 2 s to avoid filter startup. Calibration only, no word data.
 low=low[t>=t[0]+2];lo,hi=np.percentile(low,[5,95]);return dict(offset=float(np.median(low)),scale=float(hi-lo),samples=len(low))

def main():
 names=['Subject1','session_20261027_102422_191698'];sessions=[ROOT/'word_rounds_data/P001'/n for n in names];trials=[load_trials(p)[0] for p in sessions];cal=[calibration_scale(p) for p in sessions]
 normalized=copy.deepcopy(trials)
 for subject,recording in enumerate(normalized):
  assert cal[subject]['scale']>0
  for t in recording:
   # 64 within-word standardized shape values already remove offset/gain.
   # Divide only the four remaining amplitude statistics by calibration range.
   v=t['features'][32];v[-4:]/=cal[subject]['scale']
 rows=[];summaries=[];cvrows=[]
 for method,data in [('original',trials),('calibration_normalized',normalized)]:
  for a,b in [(0,1),(1,0)]:
   train,test=data[a],data[b];scores=[]
   for m in cross.MODELS:
    c=0
    for held in [1,2,3]:
     tr=[t for t in train if t['round']!=held];va=[t for t in train if t['round']==held];pred=cross.predict(tr,va,m);c+=int((pred==[WORDS.index(t['word']) for t in va]).sum())
    scores.append(c);cvrows.append(dict(method=method,training=names[a],model=m,correct=c,n=24))
   selected=cross.MODELS[int(np.argmax(scores))];pred=cross.predict(train,test,selected);y=np.array([WORDS.index(t['word']) for t in test]);correct=int((pred==y).sum())
   row=dict(method=method,training=names[a],testing=names[b],selected_model=selected,correct=correct,n=24,accuracy_percent=100*correct/24,by_round={str(g):int(((pred==y)&np.array([t['round']==g for t in test])).sum()) for g in [1,2,3]})
   summaries.append(row);print(json.dumps(row),flush=True)
   for t,q in zip(test,pred):rows.append(dict(method=method,training=names[a],testing=names[b],round=t['round'],actual=t['word'],predicted=WORDS[q],correct=WORDS[q]==t['word']))
 # Reproduce previous result exactly as a baseline check.
 old=json.loads((ROOT/'experiments/cross_recording_20261029/results.json').read_text())['results']
 assert [s['correct'] for s in summaries[:2]]==[s['test_correct'] for s in old]
 for i,recording in enumerate(normalized):
  for j,tr in enumerate(recording):assert np.array_equal(tr['features'][32][:64],trials[i][j]['features'][32][:64])
 pd.DataFrame(summaries).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(rows).to_csv(OUT/'predictions.csv',index=False);pd.DataFrame(cvrows).to_csv(OUT/'model_selection.csv',index=False)
 (OUT/'results.json').write_text(json.dumps(dict(subjects_confirmed_different_by_user=True,calibration=dict(zip(names,cal)),results=summaries,method='Same 68 original belt features; last four amplitude statistics divided by own 5th-95th percentile belt range from normal-breathing calibration, smoothed at 5 Hz, first 2 seconds excluded. First 64 per-word standardized shape features and DTW unchanged.',validation='Source-only model selection by training-subject leave-one-round-out. Source-only fitted feature scaler. Target subject normal-breathing calibration used only for unlabeled gain normalization. No target word samples/labels used for fitting or selection. Known word windows.',baseline_reproduced=True),indent=2))
 print('Calibration:',json.dumps(cal))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
