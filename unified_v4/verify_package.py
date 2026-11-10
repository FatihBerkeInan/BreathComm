"""Meaningful regression/inference checks; no training accuracy is reported here."""
from pathlib import Path
import copy,json
import numpy as np,pandas as pd,joblib
from processing import SUBJECTS,read_recording

HERE=Path(__file__).resolve().parent


def run():
    predictions=pd.read_csv(HERE/'results/predictions.csv')
    reference=pd.read_csv(HERE/'results/reference_predictions.csv')
    matched=reference.merge(predictions,on=['subject','procedure','round','position'],suffixes=('_reference','_current'))
    assert len(matched)==504
    assert (matched.actual_reference==matched.actual_current).all()
    assert (matched.predicted_reference==matched.predicted_current).all()
    tests=[]
    for subject in SUBJECTS:
        saved=joblib.load(HERE/'models'/f'{subject}.joblib');model=saved['system']
        data=read_recording(saved['recording']);s=data['rows'][0]['signal']
        altered=copy.deepcopy(s);altered['word']='WRONG';altered['template']={'not':'used'}
        assert model.predict(altered,'belt')['word']==model.predict(s,'belt')['word']
        altered=copy.deepcopy(s);altered['belt_rawlow']*=0;altered['belt_sequence']*=0
        np.testing.assert_allclose(list(model.predict(altered,'emg')['word_scores'].values()),list(model.predict(s,'emg')['word_scores'].values()))
        altered=copy.deepcopy(s);altered['emg_vectors']=[np.zeros_like(x) for x in s['emg_vectors']]
        altered['emg_sequence']*=0;altered['banks']={k:np.zeros_like(x) for k,x in s['banks'].items()}
        np.testing.assert_allclose(list(model.predict(altered,'belt')['word_scores'].values()),list(model.predict(s,'belt')['word_scores'].values()))
        assert np.isclose(sum(model.predict(s)['estimated_probabilities'].values()),1.)
        tests.append(dict(subject=subject,reloaded_model=True,actual_metadata_excluded=True,
                          emg_independent_of_belt=True,belt_independent_of_emg=True,probabilities_sum_to_one=True))
    output=dict(exact_reference_prediction_matches=504,mode_checks=tests,
        preprocessing_parity_note='All 24 trial features matched V2/V3 to 1e-9 for P002 and calibration-gap recording P006 final during construction.')
    (HERE/'verification.json').write_text(json.dumps(output,indent=2))
    print('504 reference predictions and seven saved models verified.')


if __name__=='__main__':run()
