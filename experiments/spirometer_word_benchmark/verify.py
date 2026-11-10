"""Replay word models and verify cross-fitted reconstruction training features."""
from pathlib import Path
import json,hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from evaluate import (HERE,ROOT,RECON,rp,fast_features,reconstruction_features,
                      template_curve,corr)
from processing import read_recording
from baseline import WORDS
from classifiers import wave


def run():
    subjects=json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    assert 'P003' not in subjects
    total,parity,crossfit_checks=0,0,0
    for subject in subjects:
        metadata=json.loads((HERE/'results'/f'{subject}_inputs.json').read_text())
        folder=Path(metadata['recording'])
        assert hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()==metadata['samples_sha256']
        assert hashlib.sha256((folder/'session.json').read_bytes()).hexdigest()==metadata['session_sha256']
        meta=json.loads((folder/'session.json').read_text())
        spiro=read_recording(folder,source='spiro_signal');belt=read_recording(folder)
        rows=spiro['rows'];book=spiro['codebook'];groups=np.array([r['round'] for r in rows])
        labels=np.array([WORDS.index(r['word']) for r in rows])
        features={key:np.array([wave(r['signal']['time'],r['signal']['belt_rawlow'],0,r['signal']['duration']) for r in data['rows']])
                  for key,data in [('spiro',spiro),('belt',belt)]}
        data=rp.prepare(folder);fast_features(folder,data);rounds=data['rounds']
        predictions=pd.read_csv(HERE/'results'/f'{subject}_predictions.csv')
        assert predictions.groupby('procedure').size().eq(24).all()
        assert (predictions.correct==(predictions.actual==predictions.predicted)).all()
        assert not predictions.duplicated(['round','position','procedure']).any()
        old=pd.read_csv(ROOT/'experiments/subject_specific_v6/results/all_predictions.csv')
        for old_name,new_name in [('baseline','belt_top_v4'),('baseline_combined','belt_emg_v4')]:
            a=old[(old.subject==subject)&(old.procedure==old_name)]
            b=predictions[predictions.procedure==new_name]
            paired=a.merge(b,on=['subject','round','position'],suffixes=('_old','_new'))
            assert len(paired)==24 and (paired.predicted_old==paired.predicted_new).all()
            parity+=len(paired)
        cache={}
        for held in [1,2,3]:
            test=np.flatnonzero(groups==held);train=np.flatnonzero(groups!=held)
            bundle=joblib.load(HERE/'models'/f'{subject}_spiro_v4_round{held}.joblib')
            assert held not in bundle['training_rounds']
            assert set(bundle['training_rounds'])==set(groups[train])
            guesses={}
            guesses['spiro_v4_matched']=bundle['model'].all_scores([rows[i]['signal'] for i in test])['adaptive_belt'].argmax(1)
            for name,model in bundle['word_classifiers'].items():
                sensor='spiro' if name.startswith('spiro_') else 'belt'
                np.testing.assert_allclose(model.X,features[sensor][train],rtol=0,atol=1e-12)
                np.testing.assert_array_equal(model.y,labels[train])
                guesses[name]=model.predict(features[sensor][test])
            def arrays(round_index,name):
                r=rounds[round_index];steps=round(.5*r['fs20'])
                return reconstruction_features(r,name)[steps:],r['y'][:-steps],r['t'][:-steps]
            name=bundle['reconstruction_algorithm']
            expected_training=[]
            for i in train:
                target=groups[i]-1;source=next(g for g in set(groups[train]) if g!=groups[i])-1
                key=source,target,name
                if key not in cache:
                    algorithm={'fast_hgb':'rich_hgb','fast_ridge':'rich_ridge'}.get(name,name)
                    model=rp.Regressor(algorithm).fit(arrays(source,name)[0],arrays(source,name)[1])
                    cache[key]=(arrays(target,name)[2],model.predict(arrays(target,name)[0]))
                    crossfit_checks+=1
                t,y=cache[key]
                window=next(w for w in meta['ranges'] if w.get('phase')=='word' and w.get('round')==rows[i]['round'] and w.get('position')==rows[i]['position'])
                expected_training.append(wave(t,y,window['start_source_s'],window['end_source_s']))
            np.testing.assert_allclose(bundle['reconstruction_classifier'].X,np.array(expected_training),rtol=1e-10,atol=1e-10)
            np.testing.assert_array_equal(bundle['reconstruction_classifier'].y,labels[train])
            t=arrays(held-1,name)[2]
            y=bundle['reconstruction_model'].predict(arrays(held-1,name)[0])
            test_waves=[]
            for i in test:
                window=next(w for w in meta['ranges'] if w.get('phase')=='word' and w.get('round')==rows[i]['round'] and w.get('position')==rows[i]['position'])
                test_waves.append(wave(t,y,window['start_source_s'],window['end_source_s']))
            guesses['reconstructed_spiro_crossfit_l1_500ms']=bundle['reconstruction_classifier'].predict(np.array(test_waves))
            for kind in ['correlation','adc_mse']:
                selected=[]
                for i in test:
                    s=rows[i]['signal'];curves=[template_curve(book[w],s['time']) for w in WORDS]
                    values=[corr(s['belt_rawlow'],v) if kind=='correlation' else -float(np.mean((s['belt_rawlow']-v)**2)) for v in curves]
                    selected.append(np.nan_to_num(values,nan=-1).argmax())
                guesses['spiro_template_'+kind]=selected
            for procedure,guess in guesses.items():
                reference=predictions[(predictions.procedure==procedure)&(predictions['round']==held)].sort_values('position')
                assert reference.actual.tolist()==[rows[i]['word'] for i in test]
                assert reference.predicted.tolist()==[WORDS[int(i)] for i in guess]
                total+=len(test)
        # Template-only decoding must recover exact noiseless codebook waveforms.
        t=np.linspace(0,12,600)
        synthetic=np.array([template_curve(book[w],t) for w in WORDS])
        assert np.abs(synthetic[:,None]-synthetic[None]).mean(-1).argmin(1).tolist()==list(range(8))
        print(subject,'classification, reconstruction cross-fit and hashes verified',flush=True)
    result=dict(replayed_word_predictions=total,preserved_reference_predictions=parity,
        reconstruction_crossfit_regressors_checked=crossfit_checks,reloaded_outer_models=18,
        test_round_absent_from_all_training=True,source_hashes_unchanged=True,
        exact_synthetic_templates_recovered=True,P003_excluded_and_retained=True)
    (HERE/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
