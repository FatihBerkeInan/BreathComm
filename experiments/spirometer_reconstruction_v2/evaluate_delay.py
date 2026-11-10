"""Separate reconstruction-latency tradeoff; delayed estimates are explicitly labeled."""
from pathlib import Path
import argparse, json, time
import offline_guard
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from pipeline import prepare, Regressor
from evaluate import ROOT, HERE, fast_features, feature

NAMES = ['ridge100', 'hgb_original', 'rich_hgb', 'fast_hgb']


def run(subject):
    start = time.monotonic()
    item = json.loads((HERE/'results'/f'{subject}_belt_input.json').read_text())
    folder = Path(item['recording'])
    data = prepare(folder)
    fast_features(folder, data)
    rounds = data['rounds']
    original = pd.read_csv(HERE/'results'/f'{subject}_belt_predictions.csv.gz')
    output, selections = [], []
    for delay in [.25, .5]:
        cache, models = {}, {}
        def arrays(i, name):
            r = rounds[i]
            steps = round(delay*r['fs20'])
            # At acquisition time t+delay, reconstruct target y(t), never y(t+delay).
            return feature(r, name, 'belt')[steps:], r['y'][:-steps], r['t'][:-steps], r['word'][:-steps]
        def predict(train, test, name):
            key = tuple(train), test, name
            if key not in cache:
                X = np.vstack([arrays(i, name)[0] for i in train])
                y = np.concatenate([arrays(i, name)[1] for i in train])
                model = Regressor('rich_hgb' if name == 'fast_hgb' else name).fit(X, y)
                cache[key] = model.predict(arrays(test, name)[0])
                if len(train) == 2:
                    models[test, name] = model
            return cache[key]
        for held in range(3):
            train = [i for i in range(3) if i != held]
            mse = {}
            for name in NAMES:
                mse[name] = float(np.mean([np.mean((arrays(v, name)[1]-predict(
                    [i for i in train if i != v], v, name))**2) for v in train]))
            chosen = min(mse, key=mse.get)
            p = predict(train, held, chosen)
            _, y, t, word = arrays(held, chosen)
            training = np.concatenate([arrays(i, chosen)[1] for i in train])
            span = max(float(np.percentile(training, 95)-np.percentile(training, 5)), 1e-8)
            selected = dict(subject=subject, delay_seconds=delay, held_round=held+1,
                            training_rounds=[i+1 for i in train], chosen=chosen, inner_mse=mse)
            selections.append(selected)
            output.append(pd.DataFrame(dict(subject=subject, delay_seconds=delay, round=held+1,
                procedure='delayed_selected', time=t, measured=y, predicted=p,
                word_phase=word, train_span=span)))
            # Equal target samples for the immediate reference and delayed estimate.
            for procedure in ['baseline', 'selected', 'conservative']:
                q = original[(original['round'] == held+1)&(original.procedure == procedure)].iloc[:len(y)]
                np.testing.assert_allclose(q.time, t, rtol=0, atol=1e-6)
                np.testing.assert_allclose(q.measured, y, rtol=0, atol=1e-6)
                output.append(pd.DataFrame(dict(subject=subject, delay_seconds=delay, round=held+1,
                    procedure='immediate_'+procedure, time=t, measured=y, predicted=q.predicted.to_numpy(),
                    word_phase=word, train_span=span)))
            path = HERE/'models'/f'{subject}_delay{int(delay*1000)}_round{held+1}.joblib'
            joblib.dump(dict(model=models[held, chosen], selection=selected, fs=data['fs']), path, compress=3)
            np.testing.assert_allclose(joblib.load(path)['model'].predict(arrays(held, chosen)[0]), p,
                                       rtol=1e-12, atol=1e-12)
            print(subject, 'delay', delay, 'round', held+1, 'complete', round(time.monotonic()-start, 1), flush=True)
    frame = pd.concat(output, ignore_index=True)
    frame.to_csv(HERE/'results'/f'{subject}_delay_predictions.csv.gz', index=False, compression='gzip')
    (HERE/'results'/f'{subject}_delay_selection.json').write_text(json.dumps(selections, indent=2))
    rows = []
    for (delay, procedure), q in frame.groupby(['delay_seconds', 'procedure']):
        y, p = q.measured.to_numpy(), q.predicted.to_numpy()
        rows.append(dict(subject=subject, delay_seconds=delay, procedure=procedure,
            n=len(y), r=float(np.corrcoef(y, p)[0, 1]) if p.std() > 1e-10 else 0.,
            r2=float(r2_score(y, p)), rmse_adc=float(np.sqrt(np.mean((y-p)**2))),
            nrmse_train_span=float(np.sqrt(np.mean(((y-p)/q.train_span.to_numpy())**2)))))
    pd.DataFrame(rows).to_csv(HERE/'results'/f'{subject}_delay_metrics.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.subject)
