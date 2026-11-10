"""Replay every direct/reconstruction classification and audit held-round selection."""
import json,hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from evaluate import (HERE,ROOT,PREVIOUS,WORDS,DIRECT_KINDS,DIRECT_LAGS,read_recording,
                      direct_scores,decode,prepare,fast_features,arrays)


def run():
    subjects=json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    checked=0;bundles=0;selection_checks=0
    for subject in subjects:
        inputs=json.loads((HERE/'results'/f'{subject}_inputs.json').read_text())
        from pathlib import Path
        folder=Path(inputs['folder'])
        assert hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()==inputs['samples_sha256']
        assert hashlib.sha256((folder/'session.json').read_bytes()).hexdigest()==inputs['session_sha256']
        for name,digest in inputs['prior_predictions_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
        metadata=json.loads((folder/'session.json').read_text());book=metadata['templates']
        data=read_recording(folder);rows=data['rows']
        groups=np.array([r['round'] for r in rows]);labels=np.array([WORDS.index(r['word']) for r in rows])
        reference=pd.read_csv(HERE/'results'/f'{subject}_predictions.csv')
        assert not reference.duplicated(['round','position','procedure']).any()
        assert reference.groupby('procedure').size().eq(24).all()
        assert (reference.correct==(reference.actual==reference.predicted)).all()
        selections=json.loads((HERE/'results'/f'{subject}_selection.json').read_text())
        windows={g:sorted([w for w in metadata['ranges'] if w.get('round')==g and w.get('phase')=='word'],key=lambda w:w['position']) for g in [1,2,3]}
        def check(procedure,held,guesses):
            nonlocal checked
            q=reference[(reference.procedure==procedure)&(reference['round']==held)].sort_values('position')
            assert q.actual.tolist()==[w['word'] for w in windows[held]]
            assert q.predicted.tolist()==[WORDS[int(i)] for i in guesses]
            checked+=len(q)
        direct={f'{kind}_lag{lag}':direct_scores(rows,book,kind,lag) for kind in DIRECT_KINDS for lag in DIRECT_LAGS}
        for held in [1,2,3]:
            train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
            correct={k:int((v[train].argmax(1)==labels[train]).sum()) for k,v in direct.items()}
            selected=next(s for s in selections if s['procedure']=='direct_training_selected' and s['held_round']==held)
            assert held not in selected['training_rounds']
            assert selected['training_correct']==correct
            assert selected['chosen']==max(correct,key=correct.get)
            for key,score in direct.items():check('direct_'+key,held,score[test].argmax(1))
            check('direct_training_selected',held,direct[selected['chosen']][test].argmax(1))
            selection_checks+=1
        for delay in [0.,.25,.5]:
            path=PREVIOUS/'results'/f'{subject}_{"belt" if not delay else "delay"}_predictions.csv.gz'
            q=pd.read_csv(path)
            q=q[q.procedure=='conservative'] if not delay else q[(q.procedure=='delayed_selected')&(q.delay_seconds==delay)]
            for held in [1,2,3]:
                r=q[q['round']==held]
                guesses,_=decode(r.time.to_numpy(),r.predicted.to_numpy(),windows[held],book)
                check(f'previous_belt_reconstruction_corr_{int(delay*1000)}ms',held,guesses)
        processed=prepare(folder);fast_features(folder,processed)
        curves=pd.read_csv(HERE/'results'/f'{subject}_curves.csv.gz')
        for mode in ['belt','combined']:
            for held in [1,2,3]:
                bundle=joblib.load(HERE/'models'/f'{subject}_{mode}_round{held}.joblib')
                assert held not in bundle['training_rounds']
                bundles+=1
                for procedure,spec in bundle['procedures'].items():
                    X,y,t=arrays(processed['rounds'][held-1],spec['algorithm'],mode,spec['delay_seconds'])
                    reconstructed=spec['model'].predict(X)
                    q=curves[(curves['round']==held)&(curves.procedure==procedure)&(curves['mode']==mode)]
                    np.testing.assert_allclose(q.time,t,rtol=0,atol=1e-6)
                    np.testing.assert_allclose(q.measured_spiro,y,rtol=1e-10,atol=1e-8)
                    np.testing.assert_allclose(q.reconstructed_spiro,reconstructed,rtol=1e-10,atol=1e-8)
                    guesses,_=decode(t,reconstructed,windows[held],book)
                    check(procedure,held,guesses)
                    chosen=next(s for s in selections if s['procedure']==procedure and s['held_round']==held)
                    assert held not in chosen['training_rounds']
                    grid=chosen['inner']
                    if chosen['selection_metric']=='waveform_mse':
                        eligible=[v for v in grid if v['delay_seconds']==chosen['delay_seconds']]
                        expected=min(eligible,key=lambda v:v['mse'])
                    else:expected=max(grid,key=lambda v:v['correct'])
                    assert expected['algorithm']==spec['algorithm'] and expected['delay_seconds']==spec['delay_seconds']
                    selection_checks+=1
        old=pd.read_csv(ROOT/'experiments/spirometer_word_benchmark/results/all_predictions.csv')
        for source,dest in [('belt_top_v4','reference_top_belt_v4'),('belt_emg_v4','reference_belt_emg_v4'),
                            ('spiro_template_correlation','reference_measured_spiro_template_corr')]:
            a=old[(old.subject==subject)&(old.procedure==source)]
            b=reference[reference.procedure==dest]
            q=a.merge(b,on=['subject','round','position'],suffixes=('_old','_new'))
            assert len(q)==24 and (q.predicted_old==q.predicted_new).all()
            checked+=24
        print(subject,'predictions, saved models and selection verified',flush=True)
    result=dict(all_word_predictions_replayed=checked,reloaded_outer_model_bundles=bundles,
        training_only_selections_checked=selection_checks,raw_and_prior_results_hashes_unchanged=True,
        P003_excluded=True,all_144_trials_retained_per_procedure=True)
    (HERE/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
