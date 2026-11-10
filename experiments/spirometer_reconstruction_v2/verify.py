"""Replay saved reconstructions and check causal features and target independence."""
from pathlib import Path
import json, hashlib, tempfile
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from pipeline import prepare
from evaluate import ROOT, HERE, feature, fast_features, NAMES


def verify_feature_isolation():
    temporary_parent = (ROOT/'tmp').resolve()
    assert temporary_parent.is_relative_to(ROOT.resolve())
    temporary_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='spiro_v2_verify_', dir=temporary_parent) as name:
        folder = Path(name).resolve()
        assert folder.is_relative_to(temporary_parent)
        fs = 1000
        t = np.arange(90000)/fs
        rng = np.random.default_rng(1707)
        frame = pd.DataFrame(dict(source_time_s=t, resp_belt=2000+300*np.sin(2*np.pi*.3*t),
            emg=40*np.sin(2*np.pi*101*t), spiro_signal=np.maximum(100*np.sin(2*np.pi*.3*t), 0)))
        meta = dict(ranges=[dict(round=i+1, phase='word', word='YES', position=1,
            start_source_s=i*30., end_source_s=(i+1)*30.) for i in range(3)])
        (folder/'session.json').write_text(json.dumps(meta))
        frame.to_csv(folder/'samples.csv', index=False)
        original = prepare(folder)
        fast_features(folder, original)
        altered = frame.copy()
        altered['spiro_signal'] = rng.uniform(0, 10000, len(t))
        altered.to_csv(folder/'samples.csv', index=False)
        changed_target = prepare(folder)
        fast_features(folder, changed_target)
        for a, b in zip(original['rounds'], changed_target['rounds']):
            assert not np.allclose(a['y'], b['y'])
            for model_name in NAMES:
                np.testing.assert_array_equal(feature(a, model_name, 'belt'), feature(b, model_name, 'belt'))
        altered = frame.copy()
        mask = (t > 20)&(t < 30)
        altered.loc[mask, 'resp_belt'] += rng.normal(1000, 100, mask.sum())
        altered.to_csv(folder/'samples.csv', index=False)
        changed_future = prepare(folder)
        fast_features(folder, changed_future)
        for round_index, (a, b) in enumerate(zip(original['rounds'], changed_future['rounds'])):
            prefix = a['t'] <= 20 if round_index == 0 else np.ones(len(a['t']), bool)
            for model_name in NAMES:
                np.testing.assert_allclose(feature(a, model_name, 'belt')[prefix],
                    feature(b, model_name, 'belt')[prefix], rtol=0, atol=1e-10)
    return dict(scrambled_spirometer_does_not_change_input_features=True,
                future_belt_changes_do_not_change_past_features=True)


def run():
    check = verify_feature_isolation()
    subjects = ['P001_historical']+json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    assert 'P003' not in subjects
    replayed, immediate_models, delayed_models = 0, 0, 0
    for subject in subjects:
        item = json.loads((HERE/'results'/f'{subject}_belt_input.json').read_text())
        folder = Path(item['recording'])
        assert hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest() == item['source_sha256']
        assert hashlib.sha256((folder/'session.json').read_bytes()).hexdigest() == item['session_sha256']
        data = prepare(folder)
        fast_features(folder, data)
        frame = pd.read_csv(HERE/'results'/f'{subject}_belt_predictions.csv.gz')
        delayed = pd.read_csv(HERE/'results'/f'{subject}_delay_predictions.csv.gz')
        expected_n = sum(len(r['y']) for r in data['rounds'])
        assert frame.groupby('procedure').size().eq(expected_n).all()
        assert not frame.duplicated(['round', 'procedure', 'time']).any()
        assert np.isfinite(frame[['measured', 'predicted']]).all().all()
        assert frame.predicted.ge(0).all()
        for held, r in enumerate(data['rounds'], start=1):
            bundle = joblib.load(HERE/'models'/f'{subject}_belt_round{held}.joblib')
            selection = bundle['selection']
            assert held not in selection['training_rounds']
            assert len(selection['training_rounds']) == 2
            assert selection['selected'] == min(selection['inner_mse'], key=selection['inner_mse'].get)
            for model_name, model in bundle['models'].items():
                q = frame[(frame['round'] == held)&(frame.procedure == model_name)]
                np.testing.assert_allclose(q.time, r['t'], rtol=0, atol=1e-6)
                np.testing.assert_allclose(q.measured, r['y'], rtol=0, atol=1e-6)
                np.testing.assert_allclose(model.predict(feature(r, model_name, 'belt')), q.predicted,
                                           rtol=1e-10, atol=1e-8)
                immediate_models += 1
                replayed += len(q)
            for procedure in ['baseline', 'selected', 'conservative']:
                policy = frame[(frame['round'] == held)&(frame.procedure == procedure)]
                ref = frame[(frame['round'] == held)&(frame.procedure == selection[procedure])]
                np.testing.assert_array_equal(policy.predicted, ref.predicted)
            for delay in [.25, .5]:
                bundle = joblib.load(HERE/'models'/f'{subject}_delay{int(delay*1000)}_round{held}.joblib')
                s = bundle['selection']
                assert held not in s['training_rounds']
                steps = round(delay*r['fs20'])
                q = delayed[(delayed['round'] == held)&(delayed.delay_seconds == delay)&
                            (delayed.procedure == 'delayed_selected')]
                np.testing.assert_allclose(q.time, r['t'][:-steps], rtol=0, atol=1e-6)
                np.testing.assert_allclose(q.measured, r['y'][:-steps], rtol=0, atol=1e-6)
                np.testing.assert_allclose(bundle['model'].predict(feature(r, s['chosen'], 'belt')[steps:]),
                                           q.predicted, rtol=1e-10, atol=1e-8)
                delayed_models += 1
                replayed += len(q)
        print(subject, 'saved predictions and source hashes verified', flush=True)
    reference = json.loads((HERE/'results/P001_historical_belt_input.json').read_text())
    assert reference['archived_baseline_max_abs_difference'] < 1e-8
    check.update(subjects=subjects, P003_excluded_and_retained=True, source_files_unchanged=True,
                 complete_round_holdouts=True, immediate_models_reloaded=immediate_models,
                 delayed_models_reloaded=delayed_models, prediction_samples_replayed=replayed,
                 historical_baseline_matches_archive=True)
    (HERE/'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
