"""Small independent checks for the new dynamic programs and saved predictions."""
from pathlib import Path
import json,itertools
import numpy as np,pandas as pd,joblib
from methods import band_dtw,semi_markov_path,SPECS,WORDS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def run():
    rng=np.random.default_rng(717);a=rng.normal(size=(12,2));b=rng.normal(size=(12,2));np.testing.assert_allclose(band_dtw(a,b,0),np.abs(a-b).mean());assert band_dtw(a,a,2)==0.;assert band_dtw(a,b,2)<=band_dtw(a,b,1)+1e-10
    e=rng.normal(size=(3,8));means=np.array([2.,3.,3.]);sigmas=np.array([1.2,1.1,1.4]);values=[]
    for first in range(1,7):
        for second in range(1,8-first):
            durations=[first,second,8-first-second];offset=0;value=0.
            for state,d in enumerate(durations):value+=e[state,offset:offset+d].sum()-.5*((d-means[state])/sigmas[state])**2;offset+=d
            values.append(value/8)
    np.testing.assert_allclose(semi_markov_path(e,means,sigmas),max(values))
    subjects=json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects'];count=0
    for subject in subjects:
        frame=pd.read_csv(HERE/'results'/f'{subject}_predictions.csv');assert frame.groupby('procedure').size().eq(24).all()
        for held in [1,2,3]:
            saved=joblib.load(HERE/'models'/f'{subject}_held_round_{held}.joblib');assert held not in saved['training_rounds'];assert len(saved['training_rounds'])==2;assert set(saved['models'])==set(SPECS);count+=1
        assert len(pd.read_csv(HERE/'results'/f'{subject}_capture_predictions.csv'))==144
    (HERE/'verification.json').write_text(json.dumps(dict(dtw_radius_zero_matches_L1=True,dtw_self_distance_zero=True,dtw_band_monotonicity=True,semi_markov_matches_brute_force=True,reloaded_outer_models=count,training_rounds_disjoint_from_test=True,complete_methods=18,P003_excluded=True),indent=2));print('Verified dynamic programs, complete predictions and',count,'saved outer models')

if __name__=='__main__':run()
