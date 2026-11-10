from pathlib import Path
import sys,pickle,itertools,json
import numpy as np,pandas as pd
from scipy.stats import spearmanr
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p));import run_breath_decoder as d
subjects=pickle.load((d.V2/'cache/signals.pkl').open('rb'));rows=[]
for subject,data in subjects.items():
 for trial in data['trials']:
  for sensor in ['EMG','Belt']:
   events=d.candidates(trial,sensor);options=d.triplets(events)
   if not options:continue
   # Detector-only selection. No template or word is consulted to choose these events.
   option=max(options,key=lambda q:sum(events[i]['height'] for i in q))
   observed=d.measured_timing(events,option);expected=d.expected_timing(trial['template'])
   for j in range(2):rows.append(dict(subject=subject,sensor=sensor,round=trial['round'],word=trial['word'],gap_number=j+1,
      template_gap_s=expected[j,0],measured_gap_s=observed[j,0],template_peak_interval_s=expected[j,2],measured_peak_interval_s=observed[j,2]))
f=pd.DataFrame(rows);f.to_csv(p/'independent_timing_comparison.csv',index=False)
summary=[]
for (subject,sensor),g in f.groupby(['subject','sensor']):
 summary.append(dict(subject=subject,sensor=sensor,n=len(g),gap_spearman=spearmanr(g.template_gap_s,g.measured_gap_s).statistic,
   gap_mae_s=float(abs(g.template_gap_s-g.measured_gap_s).mean()),peak_interval_spearman=spearmanr(g.template_peak_interval_s,g.measured_peak_interval_s).statistic))
s=pd.DataFrame(summary);s.to_csv(p/'independent_timing_statistics.csv',index=False)
print(s.groupby('sensor')[['gap_spearman','gap_mae_s','peak_interval_spearman']].mean().round(3).to_string())
# Check trained inference using a trial stripped of actual word/template metadata.
from hybrid_model import predict
from elastic_models import sequence
features=pickle.load((d.V2/'cache/feature_matrices.pkl').open('rb'))
for subject,data in subjects.items():
 import joblib
 model=joblib.load(p/'models'/f'{subject}_hybrid.joblib');trial=data['trials'][0]
 bare={k:trial[k] for k in ['time','banks','belt_rawlow']}
 ef=[features[subject][f'emg/median_abs_{w}/shape32'][0] for w in [13,25,51]]
 a=predict(model,trial,sequence(trial,'v1_belt',False),ef)
 b=predict(model,bare,sequence(trial,'v1_belt',False),ef)
 assert a['word']==b['word'];np.testing.assert_allclose(a['word_scores'],b['word_scores'])
 assert np.isclose(a['breath_word_probabilities'].sum(),1)
print('All seven saved hybrid models produce identical output without actual word/template metadata.')

# Additional conditional diagnostics from decoded event triples.
f=pd.read_csv(p/'timing_comparison.csv');b=pd.read_csv(p/'breath_probabilities.csv')
rows=[]
for (subject,sensor),g in f.groupby(['subject','sensor']):
 rows.append(dict(subject=subject,sensor=sensor,measured_pairs=len(g),
  gap_spearman=spearmanr(g.template_gap_s,g.measured_gap_s).statistic,
  gap_mae_s=np.mean(abs(g.template_gap_s-g.measured_gap_s)),
  onset_interval_spearman=spearmanr(g.template_onset_interval_s,g.measured_onset_interval_s).statistic,
  peak_interval_spearman=spearmanr(g.template_peak_interval_s,g.measured_peak_interval_s).statistic))
pd.DataFrame(rows).to_csv(p/'timing_statistics.csv',index=False)
cols=['subject','round','position','breath'];e=b[b.sensor=='EMG'];r=b[b.sensor=='Belt']
z=e.merge(r,on=cols,suffixes=('_emg','_belt'))
z['emg_minus_belt_peak_s']=z.peak_s_emg-z.peak_s_belt
z['emg_minus_belt_onset_s']=z.onset_s_emg-z.onset_s_belt
z[cols+['emg_minus_belt_peak_s','emg_minus_belt_onset_s']].to_csv(p/'cross_sensor_lags.csv',index=False)
assert np.allclose(b[['p_depth_small','p_depth_medium','p_depth_large']].sum(1),1)
assert np.allclose(b[['p_duration_short','p_duration_medium','p_duration_long']].sum(1),1)
