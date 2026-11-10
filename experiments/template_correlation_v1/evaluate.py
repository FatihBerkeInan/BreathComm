"""Template correlation directly on belt or after subject-specific reconstruction."""
from pathlib import Path
import argparse,json,time,hashlib
import offline_guard
import numpy as np
import pandas as pd
import joblib
from scipy import ndimage
from threadpoolctl import threadpool_limits
from processing import read_recording
from pipeline import prepare,Regressor,BASELINE,causal,mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREVIOUS=ROOT/'experiments/spirometer_reconstruction_v2'
WORDS=['YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM']
ALGORITHMS=['ridge100','hgb_original','rich_hgb','fast_hgb']
DELAYS=[0.,.25,.5]
DIRECT_KINDS=['level','derivative','positive_derivative']
DIRECT_LAGS=[0.,-.5,.25,.5,1.]


def template_curve(template,t):
    y=np.zeros(len(t))
    for b in template['breaths']:
        active=(t>=b['start'])&(t<b['start']+b['inspiration_s'])
        y[active]=b['amplitude']*np.sin(np.pi*(t[active]-b['start'])/b['inspiration_s'])**2
    return y


def correlations(y,curves):
    a=y-y.mean();b=curves-curves.mean(1,keepdims=True)
    return b@a/(np.linalg.norm(b,axis=1)*np.linalg.norm(a)+1e-12)


def decode(t,y,windows,book,lag=0.):
    out=[];scores=[]
    for window in windows:
        mask=(t>=window['start_source_s'])&(t<window['end_source_s'])
        assert mask.sum()>10
        local=t[mask]-window['start_source_s']-lag
        curves=np.array([template_curve(book[w],local) for w in WORDS])
        score=correlations(y[mask],curves)
        out.append(int(score.argmax()));scores.append(score)
    return np.array(out),np.array(scores)


def fast_features(folder,data):
    frame=pd.read_csv(folder/'samples.csv',usecols=['source_time_s','resp_belt'])
    fs=data['fs'];step=round(fs/20)
    for r in data['rounds']:
        windows=[w for w in data['metadata']['ranges'] if w.get('round')==r['round']]
        a=frame[(frame.source_time_s>=min(w['start_source_s'] for w in windows))&
                (frame.source_time_s<max(w['end_source_s'] for w in windows))]
        b=a.resp_belt.to_numpy(float);columns=[]
        for cutoff in [10,20]:
            low=causal(b,fs,cutoff,'lowpass',1)
            d=mean(np.r_[0,np.diff(low)]*fs,round(fs*.02))
            columns.extend([low,d,np.maximum(d,0),np.minimum(d,0)])
        x=np.column_stack(columns);n=len(x)//step
        x=x[:n*step].reshape(n,step,8).mean(1);keep=np.arange(n)>=round(4*fs/step)
        r['fast']=np.column_stack([r['old']['belt'],r['rich']['belt'][:,:22],x[keep]])


def features(r,name,mode):
    if name.startswith('fast_'):
        return r['fast'] if mode=='belt' else np.column_stack([r['fast'],r['rich']['emg']])
    return r['old' if name in BASELINE else 'rich'][mode]


def arrays(r,name,mode,delay):
    X=features(r,name,mode);steps=round(delay*r['fs20'])
    if not steps:return X,r['y'],r['t']
    return X[steps:],r['y'][:-steps],r['t'][:-steps]


def direct_scores(rows,book,kind,lag):
    results=[]
    for row in rows:
        s=row['signal'];t=s['time'];y=s['belt_rawlow'].copy()
        if kind!='level':
            dt=np.median(np.diff(t));y=ndimage.gaussian_filter1d(y,.08/dt,mode='nearest')
            y=np.gradient(y,t)
            if kind=='positive_derivative':y=np.maximum(y,0)
        curves=np.array([template_curve(book[w],t-lag) for w in WORDS])
        results.append(correlations(y,curves))
    return np.array(results)


def run(subject):
    start=time.monotonic()
    assert subject in json.loads((ROOT/'analysis_cohort.json').read_text())['included_subjects']
    folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    meta=json.loads((folder/'session.json').read_text());book=meta['templates']
    belt=read_recording(folder);rows=belt['rows']
    labels=np.array([WORDS.index(r['word']) for r in rows]);groups=np.array([r['round'] for r in rows])
    windows={g:sorted([w for w in meta['ranges'] if w.get('phase')=='word' and w.get('round')==g],key=lambda w:w['position']) for g in [1,2,3]}
    output=[];selections=[];curve_rows=[];replay_checks=0
    def record(procedure,held,p,scores=None):
        ix=np.flatnonzero(groups==held)
        assert len(p)==len(ix)==8
        for j,(i,guess) in enumerate(zip(ix,p)):
            row=dict(subject=subject,round=held,position=rows[i]['position'],actual=rows[i]['word'],
                procedure=procedure,predicted=WORDS[int(guess)],correct=int(guess)==labels[i])
            if scores is not None:
                row.update({f'correlation_{w}':float(scores[j,k]) for k,w in enumerate(WORDS)})
            output.append(row)
    direct={f'{kind}_lag{lag}':direct_scores(rows,book,kind,lag) for kind in DIRECT_KINDS for lag in DIRECT_LAGS}
    for held in [1,2,3]:
        train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
        correct={k:int((v[train].argmax(1)==labels[train]).sum()) for k,v in direct.items()}
        chosen=max(correct,key=correct.get)
        for key,score in direct.items():record('direct_'+key,held,score[test].argmax(1),score[test])
        record('direct_training_selected',held,direct[chosen][test].argmax(1),direct[chosen][test])
        selections.append(dict(subject=subject,held_round=held,procedure='direct_training_selected',chosen=chosen,
            training_rounds=sorted(set(groups[train].tolist())),training_correct=correct))
    # Apply exactly the fixed template rule to the prior reconstruction outputs.
    previous_paths=[]
    for delay in DELAYS:
        path=PREVIOUS/'results'/f'{subject}_{"belt" if not delay else "delay"}_predictions.csv.gz'
        previous_paths.append(path)
        q=pd.read_csv(path)
        q=q[q.procedure=='conservative'] if not delay else q[(q.procedure=='delayed_selected')&(q.delay_seconds==delay)]
        for held in [1,2,3]:
            r=q[q['round']==held]
            p,scores=decode(r.time.to_numpy(),r.predicted.to_numpy(),windows[held],book)
            record(f'previous_belt_reconstruction_corr_{int(delay*1000)}ms',held,p,scores)
    data=prepare(folder);fast_features(folder,data);rounds=data['rounds']
    for mode in ['belt','combined']:
        cache={}
        def fit_predict(train,test,name,delay):
            key=tuple(train),test,name,delay
            if key not in cache:
                a=[arrays(rounds[i],name,mode,delay) for i in train]
                X=np.vstack([v[0] for v in a]);y=np.concatenate([v[1] for v in a])
                algorithm='rich_hgb' if name=='fast_hgb' else name
                model=Regressor(algorithm).fit(X,y)
                xt,truth,t=arrays(rounds[test],name,mode,delay)
                p=model.predict(xt)
                cache[key]=(p,model,t,truth)
            return cache[key]
        for held in [1,2,3]:
            train=[g-1 for g in [1,2,3] if g!=held]
            inner={}
            for delay in DELAYS:
                for name in ALGORITHMS:
                    errors=[];correct=0
                    for validation in train:
                        p,_,t,truth=fit_predict([i for i in train if i!=validation],validation,name,delay)
                        guesses,_=decode(t,p,windows[validation+1],book)
                        actual=np.array([WORDS.index(w['word']) for w in windows[validation+1]])
                        correct+=int((guesses==actual).sum());errors.append(float(np.mean((p-truth)**2)))
                    inner[delay,name]=dict(mse=float(np.mean(errors)),correct=correct)
            chosen_by_delay={}
            for delay in DELAYS:
                eligible=[key for key in inner if key[0]==delay]
                chosen_by_delay[delay]=min(eligible,key=lambda k:inner[k]['mse'])
            word_choice=max(inner,key=lambda k:inner[k]['correct'])
            specs={f'{mode}_reconstructed_corr_mse_{int(delay*1000)}ms':key for delay,key in chosen_by_delay.items()}
            specs[f'{mode}_reconstructed_corr_word_selected']=word_choice
            bundles={}
            for procedure,(delay,name) in specs.items():
                p,model,t,truth=fit_predict(train,held-1,name,delay)
                guesses,scores=decode(t,p,windows[held],book)
                record(procedure,held,guesses,scores)
                bundles[procedure]=dict(model=model,algorithm=name,delay_seconds=delay)
                selections.append(dict(subject=subject,held_round=held,procedure=procedure,chosen=name,
                    delay_seconds=delay,training_rounds=[i+1 for i in train],
                    selection_metric='word_accuracy' if procedure.endswith('word_selected') else 'waveform_mse',
                    inner=[dict(algorithm=n,delay_seconds=d,**v) for (d,n),v in inner.items()]))
                # Selected held-out waveforms are retained for replay and visual inspection.
                curve_rows.append(pd.DataFrame(dict(subject=subject,mode=mode,round=held,procedure=procedure,
                    time=t,measured_spiro=truth,reconstructed_spiro=p)))
            path=HERE/'models'/f'{subject}_{mode}_round{held}.joblib'
            joblib.dump(dict(procedures=bundles,held_round=held,training_rounds=[i+1 for i in train],mode=mode),path,compress=3)
            restored=joblib.load(path)
            for procedure,spec in restored['procedures'].items():
                X,_,_=arrays(rounds[held-1],spec['algorithm'],mode,spec['delay_seconds'])
                np.testing.assert_allclose(spec['model'].predict(X),bundles[procedure]['model'].predict(X),rtol=1e-12,atol=1e-12)
                replay_checks+=1
            print(subject,mode,'round',held,'complete',round(time.monotonic()-start,1),'seconds',flush=True)
    reference=pd.read_csv(ROOT/'experiments/spirometer_word_benchmark/results/all_predictions.csv')
    for previous,new_name in [('belt_top_v4','reference_top_belt_v4'),('belt_emg_v4','reference_belt_emg_v4'),
                             ('spiro_template_correlation','reference_measured_spiro_template_corr')]:
        q=reference[(reference.subject==subject)&(reference.procedure==previous)]
        assert len(q)==24
        for held in [1,2,3]:
            a=q[q['round']==held].sort_values('position')
            assert a.actual.tolist()==[w['word'] for w in windows[held]]
            record(new_name,held,np.array([WORDS.index(v) for v in a.predicted]))
    result=pd.DataFrame(output)
    assert result.groupby('procedure').size().eq(24).all()
    result.to_csv(HERE/'results'/f'{subject}_predictions.csv',index=False)
    pd.concat(curve_rows,ignore_index=True).to_csv(HERE/'results'/f'{subject}_curves.csv.gz',index=False,compression='gzip')
    (HERE/'results'/f'{subject}_selection.json').write_text(json.dumps(selections,indent=2))
    (HERE/'results'/f'{subject}_inputs.json').write_text(json.dumps(dict(subject=subject,folder=str(folder),
        samples_sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),
        session_sha256=hashlib.sha256((folder/'session.json').read_bytes()).hexdigest(),
        prior_predictions_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(previous_paths)},
        saved_model_procedures_replayed=replay_checks,seconds=time.monotonic()-start),indent=2))
    print(result.groupby('procedure').correct.sum().to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.subject)
