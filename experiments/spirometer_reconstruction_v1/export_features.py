"""Export sensor features only; no native ML fitting or network clients."""
from pathlib import Path
import argparse,json,base64
import offline_guard
import numpy as np,pandas as pd,joblib
from pipeline import prepare

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def encode(x,dtype='<f4'):return base64.b64encode(np.asarray(x,dtype=dtype).tobytes()).decode('ascii')

def run(subject,group):
    if subject=='P001_historical':folder=ROOT/'word_rounds_data/P001/session_20261027_102422_191698'
    elif subject=='P001_older':folder=ROOT/'word_rounds_data/P001/session_20261020_231037_227334'
    else:
        assert subject in json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects'];folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    path=HERE/'cache'/f'{subject}.joblib'
    if path.exists():data=joblib.load(path)
    else:data=prepare(folder);joblib.dump(data,path)
    r=data['rounds'][group-1];X=np.column_stack([r['old']['belt'],r['rich']['belt'][:,:22]])
    out=dict(subject=subject,round=group,n=len(X),p=X.shape[1],x=encode(X),y=encode(r['y'],'<f8'),t=encode(r['t'],'<f8'),word=r['word'].astype(int).tolist(),old_baseline=None)
    reference=folder/'analysis_ml/reconstruction_heldout_predictions.csv'
    if reference.exists():
        old=pd.read_csv(reference);old=old[(old.inputs=='Respiratory belt')&(old.test_round==group)]
        np.testing.assert_allclose(old.source_time_s,r['t'],atol=1e-6,rtol=0);np.testing.assert_allclose(old.spirometer,r['y'],atol=1e-5,rtol=0)
        out['old_baseline']=encode(old.prediction.to_numpy(),'<f8')
    print(json.dumps(out,separators=(',',':')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);p.add_argument('--round',type=int,required=True);a=p.parse_args();run(a.subject,a.round)
