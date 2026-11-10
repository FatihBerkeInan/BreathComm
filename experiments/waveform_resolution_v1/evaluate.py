"""Controlled point-resolution comparison on the current six-subject V4 cohort."""
from pathlib import Path
import argparse,json,time,hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from baseline import System,Components,WORDS,WEIGHTS,mix
from resolution import VARIANTS,distance_matrix,scores_from_distances,predict_bundle

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def run(subject):
    start=time.monotonic()
    assert subject in json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    data=read_recording(folder);rows=data['rows'];book=data['codebook']
    signals=[r['signal'] for r in rows];labels=np.array([WORDS.index(r['word']) for r in rows])
    rounds=np.array([r['round'] for r in rows])
    distances={variant:distance_matrix(signals,variant) for variant in VARIANTS}
    reference=pd.read_csv(ROOT/'experiments/subject_specific_v6/results/all_predictions.csv')
    reference=reference[(reference.subject==subject)&(reference.procedure=='baseline')]
    predictions,selections=[],[]
    checks=0
    for held in [1,2,3]:
        train=np.flatnonzero(rounds!=held);test=np.flatnonzero(rounds==held)
        baseline=System().fit([rows[i] for i in train],book)
        outer=baseline.model.scores([signals[i] for i in test])
        original=mix(outer['B'],outer['C'],baseline.config['belt_breath_weight'],outer['C_valid'])
        previous=reference[reference['round']==held].sort_values('position')
        assert [WORDS[j] for j in original.argmax(1)]==previous.predicted.tolist()
        inner_c=[];inner_valid=[];truth=[];inner_splits=[]
        for validation in sorted(set(rounds[train])):
            a=train[rounds[train]!=validation];b=train[rounds[train]==validation]
            components=Components().fit([signals[i] for i in a],[rows[i]['word'] for i in a],book,baseline.config['breath_specs'])
            v=components.scores([signals[i] for i in b])
            inner_c.append(v['C']);inner_valid.append(v['C_valid']);truth.extend(labels[b]);inner_splits.append((a,b))
        c=np.concatenate(inner_c);valid=np.concatenate(inner_valid);truth=np.array(truth)
        inner_correct={};weights={};outer_scores={'preserved_v4':original}
        inner_wave_counts={}
        for variant in VARIANTS:
            inner_b=np.concatenate([scores_from_distances(distances[variant],labels,a,b) for a,b in inner_splits])
            b=scores_from_distances(distances[variant],labels,train,test)
            weight=max(WEIGHTS,key=lambda w:int((mix(inner_b,c,w,valid).argmax(1)==truth).sum()))
            weights[variant]=weight
            inner_correct[variant]=int((mix(inner_b,c,weight,valid).argmax(1)==truth).sum())
            inner_wave_counts[variant]=int((inner_b.argmax(1)==truth).sum())
            outer_scores['hybrid_'+variant]=mix(b,outer['C'],weight,outer['C_valid'])
            outer_scores['waveform_'+variant]=b
            outer_scores['frozen_weight_'+variant]=mix(b,outer['C'],baseline.config['belt_breath_weight'],outer['C_valid'])
        np.testing.assert_allclose(outer_scores['hybrid_legacy_32_to_96'],original,rtol=1e-8,atol=1e-8)
        assert weights['legacy_32_to_96']==baseline.config['belt_breath_weight']
        selected=max(inner_correct,key=inner_correct.get)
        conservative=selected if inner_correct[selected]>=inner_correct['legacy_32_to_96']+2 else 'legacy_32_to_96'
        wave_choice=max(inner_wave_counts,key=inner_wave_counts.get)
        outer_scores['selected_resolution_hybrid']=outer_scores['hybrid_'+selected]
        outer_scores['conservative_resolution_hybrid']=outer_scores['hybrid_'+conservative]
        outer_scores['selected_resolution_waveform']=outer_scores['waveform_'+wave_choice]
        selections.append(dict(subject=subject,held_round=held,training_rounds=sorted(set(rounds[train].tolist())),
            selected=selected,conservative=conservative,waveform_selected=wave_choice,inner_correct=inner_correct,
            inner_wave_correct=inner_wave_counts,weights=weights,baseline_config=baseline.config))
        bundle=dict(baseline=baseline,weights=weights,selected=selected,conservative=conservative,
            held_round=held,training_rounds=sorted(set(rounds[train].tolist())))
        path=HERE/'models'/f'{subject}_round{held}.joblib'
        joblib.dump(bundle,path,compress=3);restored=joblib.load(path)
        for variant in VARIANTS:
            replay=predict_bundle(restored,[signals[i] for i in test],variant)
            np.testing.assert_allclose(replay,outer_scores['hybrid_'+variant],rtol=1e-10,atol=1e-10)
            checks+=len(test)
        for procedure,scores in outer_scores.items():
            for i,guess in zip(test,scores.argmax(1)):
                predictions.append(dict(subject=subject,round=held,position=rows[i]['position'],actual=rows[i]['word'],
                    procedure=procedure,predicted=WORDS[int(guess)],correct=int(guess)==labels[i]))
        print(subject,'round',held,'complete',round(time.monotonic()-start,1),'seconds',flush=True)
    pd.DataFrame(predictions).to_csv(HERE/'results'/f'{subject}_predictions.csv',index=False)
    (HERE/'results'/f'{subject}_selection.json').write_text(json.dumps(selections,indent=2))
    (HERE/'results'/f'{subject}_inputs.json').write_text(json.dumps(dict(subject=subject,recording=str(folder),
        samples_sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),
        session_sha256=hashlib.sha256((folder/'session.json').read_bytes()).hexdigest(),
        source_samples_per_word=[len(s['belt20_phase']) for s in signals],
        saved_prediction_scores_verified=checks,seconds=time.monotonic()-start),indent=2))
    print(pd.DataFrame(predictions).groupby('procedure').correct.sum().to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.subject)
