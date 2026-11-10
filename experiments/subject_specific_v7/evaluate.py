"""Held-round evaluation of 18 predeclared regularized belt models and V4 hybrids."""
from pathlib import Path
import sys, json, hashlib, time
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from baseline import Components, WORDS, mix
from metric_models import MetricModel, SPECS


def run():
    start = time.monotonic()
    subjects = json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    assert 'P003' not in subjects
    for directory in ['results', 'models']:
        (HERE/directory).mkdir(exist_ok=True)
    all_predictions, selections, inputs = [], [], []
    reference = pd.read_csv(ROOT/'unified_v4/results/predictions.csv')
    for subject in subjects:
        folder = next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
        data = read_recording(folder)
        rows, book = data['rows'], data['codebook']
        groups = np.array([r['round'] for r in rows])
        labels = np.array([WORDS.index(r['word']) for r in rows])
        inputs.append(dict(subject=subject, recording=str(folder),
                           samples_sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),
                           metadata_sha256=hashlib.sha256((folder/'session.json').read_bytes()).hexdigest()))
        for held in [1, 2, 3]:
            train, test = np.flatnonzero(groups != held), np.flatnonzero(groups == held)
            bundle = joblib.load(ROOT/'experiments/subject_specific_v6/models'/f'{subject}_held_round_{held}.joblib')
            baseline = bundle['baseline']
            assert set(bundle['training_rounds']) == set(groups[train])
            signals = [rows[i]['signal'] for i in test]
            base = baseline.all_scores(signals)['adaptive_belt']
            ref = reference[(reference.subject == subject)&(reference.procedure == 'adaptive_belt')&
                            (reference['round'] == held)].sort_values('position')
            assert [WORDS[j] for j in base.argmax(1)] == ref.predicted.tolist()
            inner_splits, inner_base, truth = [], [], []
            for validation in sorted(set(groups[train])):
                a, b = train[groups[train] != validation], train[groups[train] == validation]
                model = Components().fit([rows[i]['signal'] for i in a],
                                         [rows[i]['word'] for i in a], book,
                                         baseline.config['breath_specs'])
                v = model.scores([rows[i]['signal'] for i in b])
                inner_base.append(mix(v['B'], v['C'], baseline.config['belt_breath_weight'], v['C_valid']))
                inner_splits.append((a, b))
                truth.extend(labels[b])
            truth = np.array(truth)
            validation_scores = {'baseline': np.concatenate(inner_base)}
            outer_scores = {'baseline': base}
            models = {}
            for representation, kind in SPECS:
                name = representation+'_'+kind
                inner = []
                for a, b in inner_splits:
                    model = MetricModel(representation, kind).fit([rows[i]['signal'] for i in a], labels[a])
                    inner.append(model.scores([rows[i]['signal'] for i in b]))
                inner = np.concatenate(inner)
                model = MetricModel(representation, kind).fit([rows[i]['signal'] for i in train], labels[train])
                outer = model.scores(signals)
                models[name] = model
                validation_scores[name], outer_scores[name] = inner, outer
                for w in [.25, .5, .75]:
                    key = f'hybrid_{name}_{w}'
                    validation_scores[key] = (1-w)*validation_scores['baseline']+w*inner
                    outer_scores[key] = (1-w)*base+w*outer
            correct = {k: int((v.argmax(1) == truth).sum()) for k, v in validation_scores.items()}
            selected = max(correct, key=correct.get)
            conservative = selected if correct[selected] >= correct['baseline']+2 else 'baseline'
            outer_scores['selected'] = outer_scores[selected]
            outer_scores['conservative'] = outer_scores[conservative]
            for procedure, scores in outer_scores.items():
                for i, guess in zip(test, scores.argmax(1)):
                    all_predictions.append(dict(subject=subject, round=held, position=rows[i]['position'],
                                                actual=rows[i]['word'], procedure=procedure,
                                                predicted=WORDS[guess], correct=labels[i] == guess))
            selections.append(dict(subject=subject, held_round=held, training_rounds=groups[train].tolist(),
                                   selected=selected, conservative=conservative, inner_correct=correct,
                                   inner_n=len(truth), baseline_config=baseline.config))
            path = HERE/'models'/f'{subject}_held_round_{held}.joblib'
            joblib.dump(dict(baseline=baseline, models=models, selected=selected, conservative=conservative,
                             training_rounds=sorted(set(groups[train].tolist())), held_round=held), path, compress=3)
            # Reload the saved candidate and check its held-out signal-only scores.
            restored = joblib.load(path)
            for name, model in restored['models'].items():
                np.testing.assert_allclose(model.scores(signals), outer_scores[name], rtol=1e-12, atol=1e-12)
            pd.DataFrame(all_predictions).to_csv(HERE/'results/predictions.csv', index=False)
            (HERE/'results/selection.json').write_text(json.dumps(selections, indent=2))
            (HERE/'results/inputs.json').write_text(json.dumps(inputs, indent=2))
            print(subject, 'round', held, 'complete;', round(time.monotonic()-start, 1), 'seconds', flush=True)
    frame = pd.DataFrame(all_predictions)
    assert frame.groupby('procedure').size().eq(144).all()
    summary = frame.groupby('procedure').correct.agg(['sum', 'size', 'mean'])
    summary.to_csv(HERE/'results/accuracy.csv')
    print(summary.sort_values('sum', ascending=False).head(15).to_string(), flush=True)
    (HERE/'verification.json').write_text(json.dumps(dict(baseline_parity_predictions=144,
        reloaded_models=18*len(SPECS), complete_outer_folds=18, P003_excluded=True,
        all_trial_coverage=1., held_out_round_disjoint=True), indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
