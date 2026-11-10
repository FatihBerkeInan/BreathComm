"""Check policy replay, complete held-out coverage, and unchanged source samples."""
from pathlib import Path
import json, hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from baseline import WORDS
from processing import read_recording
from predict import score_bundle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run():
    predictions = pd.read_csv(HERE/'results/predictions.csv')
    checked = 0
    for item in json.loads((HERE/'results/inputs.json').read_text()):
        subject = item['subject']
        folder = ROOT/'word_rounds_data_new/word_rounds_data'/subject/Path(item['recording']).name
        assert hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest() == item['samples_sha256']
        assert hashlib.sha256((folder/'session.json').read_bytes()).hexdigest() == item['metadata_sha256']
        rows = read_recording(folder)['rows']
        for held in [1, 2, 3]:
            bundle = joblib.load(HERE/'models'/f'{subject}_held_round_{held}.joblib')
            assert held not in bundle['training_rounds']
            signals = [r['signal'] for r in rows if r['round'] == held]
            for policy in ['conservative', 'selected']:
                scores = score_bundle(bundle, signals, policy)
                ref = predictions[(predictions.subject == subject)&(predictions['round'] == held)&
                                  (predictions.procedure == policy)].sort_values('position')
                assert [WORDS[j] for j in scores.argmax(1)] == ref.predicted.tolist()
                checked += len(signals)
    for _, group in predictions.groupby('procedure'):
        assert len(group) == 144
        assert not group.duplicated(['subject', 'round', 'position']).any()
        assert (group.correct == (group.actual == group.predicted)).all()
    verification = json.loads((HERE/'verification.json').read_text())
    verification.update(policy_predictions_replayed=checked, raw_and_session_hashes_unchanged=True,
                        unique_complete_trial_coverage_all_methods=True)
    (HERE/'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
