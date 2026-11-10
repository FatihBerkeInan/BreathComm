"""Subject-specific, causal spirometer reconstruction with nested held-round tests."""
from pathlib import Path
import argparse, json, time, hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score, roc_auc_score
from threadpoolctl import threadpool_limits
from pipeline import prepare, Regressor, BASELINE, causal, mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Frozen before the experiment: original family plus six dynamics challengers.
NAMES = BASELINE+['rich_hgb', 'rich_hurdle', 'rich_sqrt', 'rich_extra', 'fast_hgb', 'fast_ridge']


def fast_features(folder, data):
    frame = pd.read_csv(folder/'samples.csv', usecols=['source_time_s', 'resp_belt'])
    fs = data['fs']
    step = round(fs/20)
    for r in data['rounds']:
        ranges = [w for w in data['metadata']['ranges'] if w.get('round') == r['round']]
        a = frame[(frame.source_time_s >= min(w['start_source_s'] for w in ranges))&
                  (frame.source_time_s < max(w['end_source_s'] for w in ranges))]
        b = a.resp_belt.to_numpy(float)
        columns = []
        for cutoff in [10, 20]:
            low = causal(b, fs, cutoff, 'lowpass', 1)
            d = mean(np.r_[0, np.diff(low)]*fs, round(fs*.02))
            columns.extend([low, d, np.maximum(d, 0), np.minimum(d, 0)])
        x = np.column_stack(columns)
        n = len(x)//step
        x = x[:n*step].reshape(n, step, 8).mean(1)
        keep = np.arange(n) >= round(4*fs/step)
        r['fast'] = np.column_stack([r['old']['belt'], r['rich']['belt'][:, :22], x[keep]])


def feature(r, name, mode):
    if name.startswith('fast_'):
        return r['fast'] if mode == 'belt' else np.column_stack([r['fast'], r['rich']['emg']])
    return r['old' if name in BASELINE else 'rich'][mode]


def run(subject, mode='belt'):
    start = time.monotonic()
    if subject == 'P001_historical':
        folder = ROOT/'word_rounds_data/P001/session_20261027_102422_191698'
    else:
        cohort = json.loads((ROOT/'analysis_cohort.json').read_text())
        assert subject in cohort['included_subjects']
        folder = next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    # Reprocess source samples; do not trust old experimental caches.
    data = prepare(folder)
    fast_features(folder, data)
    rounds = data['rounds']
    cache, fitted, selections, output = {}, {}, [], []
    def predict(train, test, name):
        key = (tuple(train), test, name)
        if key not in cache:
            X = np.vstack([feature(rounds[i], name, mode) for i in train])
            y = np.concatenate([rounds[i]['y'] for i in train])
            algorithm = {'fast_hgb': 'rich_hgb', 'fast_ridge': 'rich_ridge'}.get(name, name)
            model = Regressor(algorithm).fit(X, y)
            cache[key] = model.predict(feature(rounds[test], name, mode))
            if len(train) == 2:
                fitted[test, name] = model
        return cache[key]
    for held in range(3):
        train = [i for i in range(3) if i != held]
        inner = {}
        for name in NAMES:
            errors = []
            for validation in train:
                y = rounds[validation]['y']
                p = predict([i for i in train if i != validation], validation, name)
                errors.append(float(np.mean((y-p)**2)))
            inner[name] = float(np.mean(errors))
        baseline = min(BASELINE, key=inner.get)
        selected = min(NAMES, key=inner.get)
        conservative = selected if inner[selected] < .95*inner[baseline] else baseline
        selections.append(dict(subject=subject, mode=mode, held_round=held+1,
            training_rounds=[i+1 for i in train], baseline=baseline, selected=selected,
            conservative=conservative, inner_mse=inner))
        training_y = np.concatenate([rounds[i]['y'] for i in train])
        span = max(float(np.percentile(training_y, 95)-np.percentile(training_y, 5)), 1e-8)
        threshold = max(1e-6, .15*np.percentile(training_y, 95))
        procedures = dict(zip(NAMES, NAMES))
        procedures.update(baseline=baseline, selected=selected, conservative=conservative)
        r = rounds[held]
        for procedure, name in procedures.items():
            p = predict(train, held, name)
            output.append(pd.DataFrame(dict(subject=subject, mode=mode, round=held+1,
                procedure=procedure, time=r['t'], word_phase=r['word'], measured=r['y'], predicted=p,
                constant_prediction=training_y.mean(), train_span=span, active_threshold=threshold)))
        models = {name: fitted[held, name] for name in set([baseline, selected, conservative])}
        path = HERE/'models'/f'{subject}_{mode}_round{held+1}.joblib'
        joblib.dump(dict(models=models, selection=selections[-1], fs=data['fs'],
                         target='recorded inspiration-only spirometer ADC'), path, compress=3)
        restored = joblib.load(path)
        for name, model in restored['models'].items():
            np.testing.assert_allclose(model.predict(feature(r, name, mode)), predict(train, held, name),
                                       rtol=1e-12, atol=1e-12)
        print(subject, mode, 'round', held+1, 'complete', round(time.monotonic()-start, 1), 'seconds', flush=True)
    predictions = pd.concat(output, ignore_index=True)
    tag = subject+'_'+mode
    predictions.to_csv(HERE/'results'/f'{tag}_predictions.csv.gz', index=False, compression='gzip')
    (HERE/'results'/f'{tag}_selection.json').write_text(json.dumps(selections, indent=2))
    metadata = dict(subject=subject, mode=mode, recording=str(folder), fs=data['fs'],
        source_sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),
        session_sha256=hashlib.sha256((folder/'session.json').read_bytes()).hexdigest(),
        seconds=time.monotonic()-start, reloaded_models_verified=True)
    reference = folder/'analysis_ml/reconstruction_heldout_predictions.csv'
    if reference.exists():
        ref = pd.read_csv(reference)
        ref = ref[ref.inputs == ('Respiratory belt' if mode == 'belt' else 'Belt + EMG')]
        candidate = predictions[predictions.procedure == 'baseline']
        np.testing.assert_allclose(candidate.time, ref.source_time_s, rtol=0, atol=1e-6)
        np.testing.assert_allclose(candidate.measured, ref.spirometer, rtol=0, atol=1e-5)
        delta = float(np.max(np.abs(candidate.predicted.to_numpy()-ref.prediction.to_numpy())))
        metadata['archived_baseline_max_abs_difference'] = delta
        # Preserve exact archived predictions separately if dependency differences occur.
        archived = candidate.copy()
        archived['procedure'] = 'archived_original'
        archived['predicted'] = ref.prediction.to_numpy()
        predictions = pd.concat([predictions, archived], ignore_index=True)
        predictions.to_csv(HERE/'results'/f'{tag}_predictions.csv.gz', index=False, compression='gzip')
    (HERE/'results'/f'{tag}_input.json').write_text(json.dumps(metadata, indent=2))
    metrics = []
    for procedure, q in predictions.groupby('procedure'):
        y, p = q.measured.to_numpy(), q.predicted.to_numpy()
        active = y > q.active_threshold.to_numpy()
        metrics.append(dict(subject=subject, mode=mode, procedure=procedure, n=len(q),
            r=float(np.corrcoef(y, p)[0, 1]) if p.std() > 1e-10 else 0.,
            r2=float(r2_score(y, p)), rmse_adc=float(np.sqrt(np.mean((y-p)**2))),
            nrmse_train_span=float(np.sqrt(np.mean(((y-p)/q.train_span.to_numpy())**2))),
            inspiration_auc=float(roc_auc_score(active, p)) if len(np.unique(active)) > 1 else None,
            word_r2=float(r2_score(y[q.word_phase], p[q.word_phase]))))
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(HERE/'results'/f'{tag}_metrics.csv', index=False)
    print(metrics[metrics.procedure.isin(['baseline', 'selected', 'conservative', 'archived_original'])].to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', required=True)
    parser.add_argument('--mode', choices=['belt', 'combined'], default='belt')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.subject, args.mode)
