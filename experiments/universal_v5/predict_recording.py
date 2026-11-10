"""Offline inference only. Actual word labels are not passed to a model."""
from pathlib import Path
import argparse,json
import pandas as pd,joblib
from processing import read_recording

HERE=Path(__file__).resolve().parent

def run(folder,mode,output):
    data=read_recording(folder);config=next(x for x in json.loads((HERE/'models/deployment.json').read_text()) if x['mode']==mode);model=joblib.load(HERE/'models'/config['file']);mapping={w:t['template_id'] for w,t in data['codebook'].items()};predictions=[]
    for row in data['rows']:
        if config['family']=='pattern':guess=model.predict(row['signal'],mapping)['word']
        else:guess=model.predict(row['signal'],data['codebook'],mode)
        predictions.append(dict(round=row['round'],position=row['position'],predicted=guess,mode=mode,family=config['family']))
    pd.DataFrame(predictions).to_csv(output,index=False);print('Saved',output)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recording',type=Path,required=True);p.add_argument('--mode',choices=['belt','emg','combined'],default='belt');p.add_argument('--output',type=Path,default=Path('universal_predictions.csv'));a=p.parse_args();run(a.recording,a.mode,a.output)
