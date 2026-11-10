"""Evaluate uploaded recordings using the unchanged original word classifiers.

Run from any folder with Anaconda Python. Raw recordings are never modified.
Only recordings with three fully observed, complete eight-word rounds qualify.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import sys

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'word_rounds_data_new' / 'word_rounds_data'
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_p001'))
import run_analysis as original

WORDS = original.WORDS
MODELS = original.CLASS_CANDIDATES
MODALITIES = original.MODALITIES
POINTS = 32
PERMUTATIONS = 5000


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect_recording(path):
    meta = json.loads((path / 'session.json').read_text())
    df = pd.read_csv(path / 'samples.csv', low_memory=False)
    t = df.source_time_s.to_numpy(float)
    windows = [r for r in meta.get('ranges', []) if r.get('phase') == 'word']
    valid = len(t) > 1 and np.isfinite(t).all() and np.all(np.diff(t) > 0)
    covered = []
    details = []
    for window in windows:
        start, end = window['start_source_s'], window['end_source_s']
        rows = df[(df.source_time_s >= start) & (df.source_time_s < end)]
        times = rows.source_time_s.to_numpy()
        complete = (len(times) > 1 and times[0]-start < .05 and end-times[-1] < .05
                    and np.diff(times).max() < .05)
        expected_label = window['word']
        if complete:
            complete = bool((rows.phase == 'word').all() and (rows.word == expected_label).all())
        if complete:
            covered.append(window)
        details.append(dict(recording=str(path.relative_to(DATA)), round=window['round'],
                            position=window['position'], word=expected_label,
                            observed_samples=len(times), complete=complete))
    counts = Counter(int(w['round']) for w in covered)
    full = (valid and len(covered) == len(windows) == 24
            and all(counts[g] == 8 for g in (1, 2, 3))
            and all({w['word'] for w in covered if w['round'] == g} == set(WORDS) for g in (1, 2, 3)))
    reason = ''
    if not valid:
        reason = 'Invalid or non-increasing timestamps'
    elif meta.get('source') != 'serial':
        full, reason = False, 'Simulation recording'
    elif not full:
        reason = f'Only {len(covered)} fully observed word trials; need 24 in three complete rounds'
    if full and not np.isfinite(df[['resp_belt', 'emg']].to_numpy(float)).all():
        full, reason = False, 'Nonfinite belt or EMG samples'
    fs = (len(t)-1)/(t[-1]-t[0]) if valid else np.nan
    fs_method = 'Whole-recording samples / timestamp duration (original method)'
    if full and np.diff(t).max() > .01:
        # A missing calibration interval must not lower the sensor sample-rate estimate.
        round_rates = []
        for group in (1, 2, 3):
            ranges = [r for r in meta['ranges'] if r.get('round') == group]
            start = min(r['start_source_s'] for r in ranges)
            end = max(r['end_source_s'] for r in ranges)
            times = t[(t >= start) & (t < end)]
            if np.diff(times).max() >= .05:
                full, reason = False, 'Acquisition gap inside an analysis round'
                break
            round_rates.append((len(times)-1)/(times[-1]-times[0]))
        if full:
            fs = float(np.median(round_rates))
            fs_method = 'Median of intact round sample rates; calibration gap excluded'
    previous = ROOT / 'word_rounds_data' / path.relative_to(DATA) / 'samples.csv'
    digest = sha256(path / 'samples.csv')
    legacy = previous.exists() and sha256(previous) == digest
    words_mask = df.phase == 'word'
    belt_words = df.loc[words_mask, 'resp_belt']
    audit = dict(recording=str(path.relative_to(DATA)), subject_folder=path.parent.name,
        metadata_participant=meta.get('participant'), metadata_status=meta.get('status'),
        legacy_identical_copy=legacy, eligible=full, exclusion_reason=reason,
        fully_observed_words=len(covered), planned_words=len(windows), samples=len(df),
        fs_hz=fs, fs_method=fs_method,
        largest_gap_s=float(np.diff(t).max()) if valid else np.nan,
        belt_max=float(df.resp_belt.max()),
        word_belt_at_least_13000_percent=float((belt_words >= 13000).mean()*100) if len(belt_words) else np.nan,
        samples_sha256=digest)
    return df, meta, audit, details


def encode(values, phase, emg=False):
    normalized = (values-values.mean(axis=0))/(values.std(axis=0)+1e-8)
    shape = np.column_stack([np.interp(np.linspace(0, 1, POINTS), phase, normalized[:, j])
                             for j in range(values.shape[1])])
    stats = np.r_[values.std(axis=0), np.percentile(values, 95, axis=0)-np.percentile(values, 5, axis=0)]
    if emg:
        stats = np.r_[stats, values.mean(axis=0)]
    return np.r_[shape.ravel(), stats], shape


def extract_trials(df, meta, fs):
    """Same causal filters, 20 Hz bin averages, and 32-point features as baseline."""
    trials = []
    step = round(fs/20)
    for group in (1, 2, 3):
        ranges = [r for r in meta['ranges'] if r.get('round') == group]
        start = min(r['start_source_s'] for r in ranges)
        end = max(r['end_source_s'] for r in ranges)
        frame = df[(df.source_time_s >= start) & (df.source_time_s < end)]
        t = frame.source_time_s.to_numpy()
        belt, emg = frame.resp_belt.to_numpy(), frame.emg.to_numpy()
        low = original.causal_filter(belt, fs, 5, 'lowpass')
        high = original.causal_filter(low, fs, .03, 'highpass', 2)
        derivative = original.trailing_mean(np.r_[0, np.diff(low)]*fs, max(1, round(fs*.05)))
        bp = original.causal_filter(emg, fs, [20, 450], 'bandpass', 4)
        envelopes = [np.log1p(np.sqrt(np.maximum(original.trailing_mean(bp**2, round(fs*w)), 0)))
                     for w in (.1, .3, 1.)]
        for band in ([20, 80], [80, 200], [200, 450]):
            bp_band = original.causal_filter(emg, fs, band, 'bandpass', 3)
            envelopes.append(np.log1p(np.sqrt(np.maximum(
                original.trailing_mean(bp_band**2, round(fs*.2)), 0))))
        n = len(frame)//step
        bt = t[step-1:n*step:step]
        B = np.column_stack([high, derivative])[:n*step].reshape(n, step, 2).mean(axis=1)
        E = np.column_stack(envelopes)[:n*step].reshape(n, step, 6).mean(axis=1)
        for window in ranges:
            if window['phase'] != 'word':
                continue
            mask = (bt >= window['start_source_s']) & (bt < window['end_source_s'])
            phase = (bt[mask]-window['start_source_s'])/(window['end_source_s']-window['start_source_s'])
            bf, bs = encode(B[mask], phase)
            ef, es = encode(E[mask], phase, emg=True)
            trials.append(dict(round=group, position=window['position'], word=window['word'],
                features=[bf, ef, np.r_[bf, ef]],
                series=[bs/np.sqrt(2), es/np.sqrt(6), np.column_stack([bs/np.sqrt(4), es/np.sqrt(12)])]))
    return trials


def fixed_classifier_results(trials, recording):
    """Additional fixed-model comparisons; these do not choose the primary result."""
    labels = np.array([WORDS.index(t['word']) for t in trials])
    groups = np.array([t['round'] for t in trials])
    rows = []
    for modal, name in enumerate(MODALITIES):
        features = np.vstack([t['features'][modal] for t in trials])
        for held in (1, 2, 3):
            train, test = np.flatnonzero(groups != held), np.flatnonzero(groups == held)
            scaler = StandardScaler().fit(features[train])
            x, xt = scaler.transform(features[train]), scaler.transform(features[test])
            distances = np.array([[original.dtw_distance(trials[i]['series'][modal], trials[j]['series'][modal])
                                   for j in train] for i in test])
            for model in MODELS:
                if model == 'dtw':
                    guesses = labels[train[distances.argmin(axis=1)]]
                elif model == '1nn':
                    guesses = labels[train[((xt[:, None]-x[None, :])**2).sum(axis=2).argmin(axis=1)]]
                elif model == 'centroid':
                    centers = np.vstack([x[labels[train] == c].mean(axis=0) for c in range(8)])
                    guesses = ((xt[:, None]-centers[None, :])**2).sum(axis=2).argmin(axis=1)
                else:
                    alpha = float(model.split('_')[1])
                    operator = np.linalg.solve(x@x.T+alpha*np.eye(len(train)), (xt@x.T).T).T
                    guesses = (operator@np.eye(8)[labels[train]]).argmax(axis=1)
                rows.append(dict(recording=recording, inputs=name, model=model, test_round=held,
                                 correct=int((guesses == labels[test]).sum()), n=len(test)))
    return rows


def main():
    audits, windows, summaries, predictions, folds, fixed, confusion = [], [], [], [], [], [], {}
    for meta_path in sorted(DATA.glob('*/*/session.json')):
        session = meta_path.parent
        df, meta, audit, details = inspect_recording(session)
        audits.append(audit)
        windows.extend(details)
        pd.DataFrame(audits).to_csv(OUT / 'recording_audit.csv', index=False)
        if not audit['eligible']:
            print('SKIP', audit['recording'], audit['exclusion_reason'], flush=True)
            continue
        recording = audit['recording']
        print('RUN', recording, flush=True)
        trials = extract_trials(df, meta, audit['fs_hz'])
        del df
        destination = OUT / 'sessions' / session.parent.name / session.name
        destination.mkdir(parents=True, exist_ok=True)
        original.OUT = destination
        original.RNG = np.random.default_rng(20261021)
        metrics, selected_folds, matrices = original.classification(trials, permutations=PERMUTATIONS)
        extra = dict(recording=recording, subject_folder=session.parent.name,
                     legacy_identical_copy=audit['legacy_identical_copy'])
        summaries.extend(dict(**extra, **row) for row in metrics)
        folds.extend(dict(**extra, **row) for row in selected_folds)
        frame = pd.read_csv(destination / 'word_trial_predictions.csv')
        for key, value in extra.items():
            frame[key] = value
        predictions.extend(frame.to_dict('records'))
        fixed.extend(fixed_classifier_results(trials, recording))
        confusion[recording] = matrices
        for filename, rows in [('accuracy.csv', summaries), ('predictions.csv', predictions),
                               ('selected_models_by_round.csv', folds), ('fixed_models_by_round.csv', fixed)]:
            pd.DataFrame(rows).to_csv(OUT / filename, index=False)
        print('DONE', recording, [(r['inputs'], r['correct']) for r in metrics], flush=True)
    pd.DataFrame(windows).to_csv(OUT / 'word_window_audit.csv', index=False)
    (OUT / 'confusion_matrices.json').write_text(json.dumps(confusion, indent=2))
    manifest = dict(data_root=str(DATA), points=POINTS, permutations=PERMUTATIONS,
        classes=WORDS, classifiers=MODELS, inputs=MODALITIES,
        evaluation='Within-recording nested leave-one-round-out; training-only scaling and classifier selection',
        feature_counts=[68, 210, 278],
        sample_rate_note='Original estimate except a calibration acquisition gap: use intact round rates',
        high_counts_note='Counts >=13000 are a saturation-risk diagnostic, not proof of clipping',
        test_scope='Known experiment word windows; not continuous decoding or cross-person generalization')
    (OUT / 'settings.json').write_text(json.dumps(manifest, indent=2))
    print('ALL COMPLETE', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
