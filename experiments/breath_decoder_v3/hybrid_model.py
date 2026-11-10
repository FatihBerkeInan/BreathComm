"""V3 inference: measured breath evidence augments the existing V2 belt matcher."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from scipy.special import softmax
import run_breath_decoder as decoder
sys.path.insert(0,str(decoder.V2))
from evaluate_fusion import normalize

HERE=Path(__file__).resolve().parent


def predict(saved,measured_trial,belt_sequence,emg_features):
    """No actual word/template/position is required in measured_trial.

    Provide time, belt_rawlow and banks from the documented sensor preprocessing.
    The known class codebook is stored in saved, not taken from the test trial.
    """
    model=saved['breath_model']
    events=decoder.candidates(measured_trial,'Belt')
    features=np.vstack([decoder.breath_features(measured_trial,e,'Belt') for e in events]) if events else np.empty((0,0))
    guess,prob,option,depth,length=decoder.decode(model['model'],events,features,model['codebook'],model['settings']['gap_weight'])
    base=saved['belt_model'].scores(belt_sequence,emg_features)['belt']
    weight=saved['breath_weight']
    scores=base if guess=='UNDETECTED' else (1-weight)*base+weight*normalize(np.log(prob+1e-8))
    return dict(word=decoder.WORDS[int(scores.argmax())],breath_decoder_word=guess,
                hybrid_word_probabilities=softmax(scores),
                word_scores=scores,breath_word_probabilities=prob,
                selected_breaths=[events[i] for i in option] if option else [],
                depth_probabilities=depth[list(option)] if option else None,
                duration_probabilities=length[list(option)] if option else None)


def save():
    selections=pd.read_csv(HERE/'hybrid_training_selection.csv')
    manifest=[]
    for subject,frame in selections[selections.breath_sensor=='Belt'].groupby('subject'):
        # Median of weights chosen inside the three training-only evaluations.
        weight=float(np.median(frame.breath_weight))
        breath=joblib.load(HERE/'models'/f'{subject}_Belt.joblib')
        belt=joblib.load(decoder.V2/'models_v2'/f'{subject}.joblib')['belt_default']
        saved=dict(breath_model=breath,belt_model=belt,breath_weight=weight,
                   subject=subject,version='V3 probabilistic breath-code hybrid')
        joblib.dump(saved,HERE/'models'/f'{subject}_hybrid.joblib')
        manifest.append(dict(subject=subject,breath_weight=weight,
            note='Fitted on all 24 trials for future inference; held-out accuracy comes from hybrid_predictions.csv'))
    (HERE/'models'/'hybrid_manifest.json').write_text(__import__('json').dumps(manifest,indent=2))


if __name__=='__main__':save()
