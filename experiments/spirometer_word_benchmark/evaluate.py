"""Spirometer vs preserved belt word decoding, plus template-agreement analysis."""
from pathlib import Path
import sys,argparse,json,time,hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from baseline import System,WORDS
from classifiers import WordClassifier,KINDS,wave
import reconstruction_pipeline as rp
sys.modules['pipeline']=rp  # Compatibility with the preserved V2 regression bundles.

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RECON=ROOT/'experiments/spirometer_reconstruction_v2'


def template_curve(template,t):
    result=np.zeros(len(t))
    for b in template['breaths']:
        active=(t>=b['start'])&(t<b['start']+b['inspiration_s'])
        result[active]=b['amplitude']*np.sin(np.pi*(t[active]-b['start'])/b['inspiration_s'])**2
    return result


def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-10 and np.std(b)>1e-10 else np.nan


def fast_features(folder,data):
    frame=pd.read_csv(folder/'samples.csv',usecols=['source_time_s','resp_belt'])
    fs=data['fs'];step=round(fs/20)
    for r in data['rounds']:
        windows=[w for w in data['metadata']['ranges'] if w.get('round')==r['round']]
        a=frame[(frame.source_time_s>=min(w['start_source_s'] for w in windows))&
                (frame.source_time_s<max(w['end_source_s'] for w in windows))]
        b=a.resp_belt.to_numpy(float);columns=[]
        for cutoff in [10,20]:
            low=rp.causal(b,fs,cutoff,'lowpass',1)
            d=rp.mean(np.r_[0,np.diff(low)]*fs,round(fs*.02))
            columns.extend([low,d,np.maximum(d,0),np.minimum(d,0)])
        x=np.column_stack(columns);n=len(x)//step
        x=x[:n*step].reshape(n,step,8).mean(1)
        keep=np.arange(n)>=round(4*fs/step)
        r['fast']=np.column_stack([r['old']['belt'],r['rich']['belt'][:,:22],x[keep]])


def reconstruction_features(r,name):
    if name.startswith('fast_'):return r['fast']
    return r['old' if name in rp.BASELINE else 'rich']['belt']


def run(subject):
    start=time.monotonic()
    assert subject in json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    meta=json.loads((folder/'session.json').read_text())
    data=read_recording(folder,source='spiro_signal')
    belt=read_recording(folder)
    rows,book=data['rows'],data['codebook']
    labels=np.array([WORDS.index(r['word']) for r in rows]);groups=np.array([r['round'] for r in rows])
    for a,b in zip(rows,belt['rows']):
        assert (a['round'],a['position'],a['word'])==(b['round'],b['position'],b['word'])
    X={}
    for key,items in [('spiro',rows),('belt',belt['rows'])]:
        X[key]=np.array([wave(r['signal']['time'],r['signal']['belt_rawlow'],0,r['signal']['duration']) for r in items])
    rd=rp.prepare(folder);fast_features(folder,rd)
    rounds=rd['rounds']
    reference=pd.read_csv(ROOT/'experiments/subject_specific_v6/results/all_predictions.csv')
    reference=reference[reference.subject==subject]
    predictions,selections,template_rows=[],[],[]
    reconstruction_cache={}
    def reconstructed(train,test,name):
        key=tuple(train),test,name
        if key not in reconstruction_cache:
            def arrays(i):
                r=rounds[i];steps=round(.5*r['fs20'])
                return reconstruction_features(r,name)[steps:],r['y'][:-steps],r['t'][:-steps]
            train_x=np.vstack([arrays(i)[0] for i in train]);train_y=np.concatenate([arrays(i)[1] for i in train])
            algorithm={'fast_hgb':'rich_hgb','fast_ridge':'rich_ridge'}.get(name,name)
            model=rp.Regressor(algorithm).fit(train_x,train_y)
            values=model.predict(arrays(test)[0])
            reconstruction_cache[key]=(arrays(test)[2],values)
        return reconstruction_cache[key]
    def word_waves(test,time_axis,values):
        out=[]
        for i in test:
            row=rows[i]
            window=next(w for w in meta['ranges'] if w.get('phase')=='word' and
                        w.get('round')==row['round'] and w.get('position')==row['position'])
            assert time_axis.min()<=window['start_source_s']+.05
            assert time_axis.max()>=window['end_source_s']-.05
            out.append(wave(time_axis,values,window['start_source_s'],window['end_source_s']))
        return np.array(out)
    for held in [1,2,3]:
        train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
        model=System().fit([rows[i] for i in train],book)
        scores=model.all_scores([rows[i]['signal'] for i in test])['adaptive_belt']
        guesses={'spiro_v4_matched':scores.argmax(1)}
        word_classifiers={}
        for procedure,new_name in [('baseline','belt_top_v4'),('baseline_combined','belt_emg_v4')]:
            q=reference[(reference.procedure==procedure)&(reference['round']==held)].sort_values('position')
            assert q.actual.tolist()==[rows[i]['word'] for i in test]
            guesses[new_name]=np.array([WORDS.index(w) for w in q.predicted])
        for key in ['spiro','belt']:
            counts={kind:0 for kind in KINDS}
            for validation in sorted(set(groups[train])):
                a=train[groups[train]!=validation];b=train[groups[train]==validation]
                for kind in KINDS:
                    p=WordClassifier(kind).fit(X[key][a],labels[a]).predict(X[key][b])
                    counts[kind]+=int((p==labels[b]).sum())
            chosen=max(counts,key=counts.get)
            classifier=WordClassifier(chosen).fit(X[key][train],labels[train])
            guesses[key+'_generic_selected']=classifier.predict(X[key][test])
            fixed=WordClassifier('mean_l1').fit(X[key][train],labels[train])
            guesses[key+'_fixed_mean_l1']=fixed.predict(X[key][test])
            word_classifiers[key+'_generic_selected']=classifier
            word_classifiers[key+'_fixed_mean_l1']=fixed
            selections.append(dict(subject=subject,held_round=held,sensor=key,chosen=chosen,
                training_rounds=sorted(set(groups[train].tolist())),inner_correct=counts))
        # Template-only rules compare ALL eight templates; no actual test word is passed.
        for kind in ['correlation','adc_mse']:
            choices=[]
            for i in test:
                s=rows[i]['signal'];y=s['belt_rawlow'];t=s['time']
                templates=[template_curve(book[w],t) for w in WORDS]
                values=[corr(y,v) if kind=='correlation' else -float(np.mean((y-v)**2)) for v in templates]
                choices.append(int(np.argmax(np.nan_to_num(values,nan=-1))))
            guesses['spiro_template_'+kind]=np.array(choices)
        # A reconstruction-to-word test needs cross-fitted TRAINING reconstructions.
        # Using the old all-round out-of-fold curves here would leak the outer test's targets.
        recon_bundle=joblib.load(RECON/'models'/f'{subject}_delay500_round{held}.joblib')
        recon_name=recon_bundle['selection']['chosen']
        assert held not in recon_bundle['selection']['training_rounds']
        train_waves=np.empty((len(train),64,2));train_lookup={int(i):j for j,i in enumerate(train)}
        for target_round in sorted(set(groups[train])):
            source_round=next(g for g in set(groups[train]) if g!=target_round)
            ix=train[groups[train]==target_round]
            tx,values=reconstructed([int(source_round)-1],int(target_round)-1,recon_name)
            for i,v in zip(ix,word_waves(ix,tx,values)):train_waves[train_lookup[int(i)]]=v
        r=rounds[held-1];steps=round(.5*r['fs20'])
        tx=r['t'][:-steps]
        values=recon_bundle['model'].predict(reconstruction_features(r,recon_name)[steps:])
        test_waves=word_waves(test,tx,values)
        recon_classifier=WordClassifier('mean_l1').fit(train_waves,labels[train])
        guesses['reconstructed_spiro_crossfit_l1_500ms']=recon_classifier.predict(test_waves)
        selections.append(dict(subject=subject,held_round=held,sensor='reconstructed',chosen='fixed_mean_l1',
            reconstruction_algorithm=recon_name,training_rounds=sorted(set(groups[train].tolist())),
            crossfit='Each training round reconstructed by regressor trained on other outer-training round only.',
            delay_seconds=.5))
        for procedure,p in guesses.items():
            for i,guess in zip(test,p):
                predictions.append(dict(subject=subject,round=held,position=rows[i]['position'],actual=rows[i]['word'],
                    procedure=procedure,predicted=WORDS[int(guess)],correct=int(guess)==labels[i]))
        path=HERE/'models'/f'{subject}_spiro_v4_round{held}.joblib'
        joblib.dump(dict(model=model,word_classifiers=word_classifiers,
            reconstruction_classifier=recon_classifier,reconstruction_model=recon_bundle['model'],
            reconstruction_algorithm=recon_name,training_rounds=sorted(set(groups[train].tolist())),held_round=held),path,compress=3)
        restored=joblib.load(path)['model']
        np.testing.assert_allclose(restored.all_scores([rows[i]['signal'] for i in test])['adaptive_belt'],scores,rtol=1e-12,atol=1e-12)
        print(subject,'classification round',held,'complete',round(time.monotonic()-start,1),flush=True)
    # Template resemblance uses fixed scheduled timing and calibration ADC amplitude.
    for delay in [0.,.25,.5]:
        if delay:
            frame=pd.read_csv(RECON/'results'/f'{subject}_delay_predictions.csv.gz')
            frame=frame[(frame.procedure=='delayed_selected')&(frame.delay_seconds==delay)]
        else:
            frame=pd.read_csv(RECON/'results'/f'{subject}_belt_predictions.csv.gz')
            frame=frame[frame.procedure=='conservative']
        for row in rows:
            window=next(w for w in meta['ranges'] if w.get('phase')=='word' and
                w.get('round')==row['round'] and w.get('position')==row['position'])
            q=frame[(frame['round']==row['round'])&(frame.time>=window['start_source_s'])&
                    (frame.time<window['end_source_s'])]
            target=template_curve(book[row['word']],q.time.to_numpy()-window['start_source_s'])
            amplitude=book[row['word']]['baseline']['amplitude']
            for sensor,column in [('measured_spiro','measured'),('reconstructed_spiro','predicted')]:
                y=q[column].to_numpy()
                template_rows.append(dict(subject=subject,round=row['round'],position=row['position'],word=row['word'],
                    delay_seconds=delay,sensor=sensor,n=len(y),r=corr(target,y),mse_adc=float(np.mean((target-y)**2)),
                    normalized_mse=float(np.mean(((target-y)/amplitude)**2)),
                    template_sse=float(np.sum((target-y)**2)),template_sst=float(np.sum((target-target.mean())**2))))
    prediction_path=HERE/'results'/f'{subject}_predictions.csv'
    if prediction_path.exists():
        old=pd.read_csv(prediction_path)
        new=pd.DataFrame(predictions)
        assert old.predicted.tolist()==new.predicted.tolist(), 'Deterministic replay mismatch'
    pd.DataFrame(predictions).to_csv(prediction_path,index=False)
    pd.DataFrame(template_rows).to_csv(HERE/'results'/f'{subject}_template_metrics.csv',index=False)
    (HERE/'results'/f'{subject}_selection.json').write_text(json.dumps(selections,indent=2))
    (HERE/'results'/f'{subject}_inputs.json').write_text(json.dumps(dict(subject=subject,recording=str(folder),
        samples_sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),
        session_sha256=hashlib.sha256((folder/'session.json').read_bytes()).hexdigest(),seconds=time.monotonic()-start),indent=2))
    print(pd.DataFrame(predictions).groupby('procedure').correct.sum().to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.subject)
