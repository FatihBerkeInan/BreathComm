"""Personalized word decoding and spirometer reconstruction from local recordings."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,time,hashlib,argparse,traceback,re
import numpy as np
import pandas as pd
import joblib
from scipy import ndimage
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from processing import read_recording
from system import System,WORDS
from pipeline import prepare,Regressor,BASELINE,causal,mean

HERE=Path(__file__).resolve().parent
MODES=['belt','combined','emg']
DELAYS=[0.,.5]


def curve(template,t):
    out=np.zeros(len(t))
    for b in template['breaths']:
        active=(t>=b['start'])&(t<b['start']+b['inspiration_s'])
        out[active]=b['amplitude']*np.sin(np.pi*(t[active]-b['start'])/b['inspiration_s'])**2
    return out


def direct_options(rows,book):
    result={}
    for kind in ['level','derivative','positive_derivative']:
        for lag in [0.,-.5,.25,.5,1.]:
            scores=[]
            for row in rows:
                s=row['signal'];t=s['time'];y=s['belt_rawlow'].copy()
                if kind!='level':
                    y=ndimage.gaussian_filter1d(y,.08/np.median(np.diff(t)),mode='nearest')
                    y=np.gradient(y,t)
                    if kind=='positive_derivative':y=np.maximum(y,0)
                a=y-y.mean();b=np.array([curve(book[w],t-lag) for w in WORDS]);b-=b.mean(1,keepdims=True)
                scores.append(b@a/(np.linalg.norm(b,axis=1)*np.linalg.norm(a)+1e-12))
            result[f'{kind}_lag{lag}']=np.array(scores)
    return result


def words(record,out):
    data=read_recording(record['recording']);rows=data['rows'];book=data['codebook']
    labels=np.array([WORDS.index(r['word']) for r in rows]);groups=np.array([r['round'] for r in rows])
    options=direct_options(rows,book);predictions=[];selections=[];quality=[]
    for row in rows:quality.append(dict(subject=record['subject'],round=row['round'],position=row['position'],**row['signal']['quality']))
    checks=0
    for held in [1,2,3]:
        train=[r for r in rows if r['round']!=held];test=[r for r in rows if r['round']==held]
        path=out/f'word_round{held}.joblib'
        if path.exists():
            saved=joblib.load(path)
            assert saved['test_round']==held and held not in saved['training_rounds']
            model=saved['system']
        else:
            model=System().fit(train,book)
            joblib.dump(dict(system=model,codebook=book,subject=record['subject'],training_rounds=[g for g in [1,2,3] if g!=held],test_round=held),path,compress=3)
        restored=joblib.load(path)['system']
        signals=[r['signal'] for r in test];scores=model.all_scores(signals);replayed=restored.all_scores(signals)
        for mode in MODES:
            values=scores['adaptive_'+mode]
            np.testing.assert_allclose(values,replayed['adaptive_'+mode],rtol=1e-12,atol=1e-12);checks+=len(test)
            for row,s,guess in zip(test,values,values.argmax(1)):
                predictions.append(dict(subject=record['subject'],round=held,position=row['position'],mode=mode,
                    procedure='v4_adaptive',actual=row['word'],predicted=WORDS[int(guess)],correct=WORDS[int(guess)]==row['word'],
                    **{f'score_{w}':float(s[j]) for j,w in enumerate(WORDS)}))
        train_ix=np.flatnonzero(groups!=held);test_ix=np.flatnonzero(groups==held)
        correct={key:int((v[train_ix].argmax(1)==labels[train_ix]).sum()) for key,v in options.items()}
        chosen=max(correct,key=correct.get)
        for row,s in zip(test,options[chosen][test_ix]):
            guess=WORDS[int(s.argmax())]
            predictions.append(dict(subject=record['subject'],round=held,position=row['position'],mode='belt',
                procedure='direct_template_training_selected',actual=row['word'],predicted=guess,correct=guess==row['word'],
                **{f'score_{w}':float(s[j]) for j,w in enumerate(WORDS)}))
        selections.append(dict(subject=record['subject'],held_round=held,training_rounds=sorted(set(groups[train_ix].tolist())),
                               v4=model.config,direct_chosen=chosen,direct_training_correct=correct))
        print(record['subject'],'word round',held,'complete',flush=True)
    pd.DataFrame(predictions).to_csv(out/'word_predictions.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'word_quality.csv',index=False)
    (out/'word_selection.json').write_text(json.dumps(selections,indent=2))
    verification=dict(word_predictions_reloaded=checks,n_word_trials=len(rows))
    (out/'word_verification.json').write_text(json.dumps(verification,indent=2))
    return verification


def fast_features(folder,data):
    frame=pd.read_csv(Path(folder)/'samples.csv',usecols=['source_time_s','resp_belt'])
    fs=data['fs'];step=round(fs/20)
    for r in data['rounds']:
        windows=[w for w in data['metadata']['ranges'] if w.get('round')==r['round']]
        a=frame[(frame.source_time_s>=min(w['start_source_s'] for w in windows))&(frame.source_time_s<max(w['end_source_s'] for w in windows))]
        b=a.resp_belt.to_numpy(float);columns=[]
        for cutoff in [10,20]:
            low=causal(b,fs,cutoff,'lowpass',1);d=mean(np.r_[0,np.diff(low)]*fs,round(fs*.02))
            columns.extend([low,d,np.maximum(d,0),np.minimum(d,0)])
        x=np.column_stack(columns);n=len(x)//step;x=x[:n*step].reshape(n,step,8).mean(1)
        keep=np.arange(n)>=round(4*fs/step)
        r['fast_belt']=np.column_stack([r['old']['belt'],r['rich']['belt'][:,:22],x[keep]])


def features(r,name,mode):
    if name=='fast_hgb':
        assert mode!='emg','Fast belt features must never enter EMG-only reconstruction'
        return r['fast_belt'] if mode=='belt' else np.column_stack([r['fast_belt'],r['rich']['emg']])
    return r['old' if name in BASELINE else 'rich'][mode]


def arrays(r,name,mode,delay):
    x=features(r,name,mode);steps=round(delay*r['fs20']);trim=round(.5*r['fs20']);n=len(r['y'])-trim
    # All modes/delays are assessed on identical target timestamps, including 0 ms.
    return x[steps:steps+n],r['y'][:n],r['t'][:n],r['word'][:n]


def reconstruction(record,out):
    data=prepare(record['recording']);fast_features(record['recording'],data);rounds=data['rounds']
    metrics=pd.read_csv(out/'reconstruction_metrics.csv').to_dict('records') if (out/'reconstruction_metrics.csv').exists() else []
    selections=json.loads((out/'reconstruction_selection.json').read_text()) if (out/'reconstruction_selection.json').exists() else []
    checks=0;bundles=0
    for mode in MODES:
        names=['ridge100','hgb_original','rich_hgb']+(['fast_hgb'] if mode!='emg' else [])
        for delay in DELAYS:
            previous=[s for s in selections if s['mode']==mode and s['delay_seconds']==delay]
            metric_rows=[s for s in metrics if s['mode']==mode and s['delay_seconds']==delay]
            prediction_path=out/f'reconstruction_{mode}_{int(delay*1000)}ms_predictions.csv.gz'
            if len(previous)==3 and len(metric_rows)==2 and prediction_path.exists():
                old=pd.read_csv(prediction_path)
                for saved_selection in previous:
                    held=saved_selection['test_round']-1
                    bundle=joblib.load(out/f'reconstruction_{mode}_{int(delay*1000)}ms_round{held+1}.joblib')
                    assert held+1 not in bundle['selection']['training_rounds']
                    xt,y,t,word=arrays(rounds[held],saved_selection['chosen'],mode,delay)
                    reference=old[old['round']==held+1]
                    np.testing.assert_allclose(reference.measured,y,rtol=1e-10,atol=1e-10)
                    np.testing.assert_allclose(reference.time,t,rtol=1e-10,atol=1e-10)
                    np.testing.assert_allclose(bundle['model'].predict(xt),reference.predicted,rtol=1e-10,atol=1e-10)
                    checks+=len(y);bundles+=1
                print(record['subject'],mode,int(delay*1000),'ms checkpoint reloaded and verified',flush=True)
                continue
            metrics=[s for s in metrics if not(s['mode']==mode and s['delay_seconds']==delay)]
            selections=[s for s in selections if not(s['mode']==mode and s['delay_seconds']==delay)]
            cache={};frames=[]
            def fit_predict(train,test,name):
                key=tuple(train),test,name
                if key not in cache:
                    a=[arrays(rounds[i],name,mode,delay) for i in train]
                    x=np.vstack([v[0] for v in a]);y=np.concatenate([v[1] for v in a])
                    fitted=Regressor('rich_hgb' if name=='fast_hgb' else name).fit(x,y)
                    xt,truth,t,word=arrays(rounds[test],name,mode,delay)
                    cache[key]=(fitted.predict(xt),fitted)
                return cache[key]
            for held in range(3):
                train=[i for i in range(3) if i!=held];mse={}
                for name in names:
                    mse[name]=float(np.mean([np.mean((arrays(rounds[v],name,mode,delay)[1]-fit_predict([i for i in train if i!=v],v,name)[0])**2) for v in train]))
                chosen=min(mse,key=mse.get)
                p,fitted=fit_predict(train,held,chosen)
                xt,y,t,word=arrays(rounds[held],chosen,mode,delay)
                train_y=np.concatenate([arrays(rounds[i],chosen,mode,delay)[1] for i in train])
                span=max(float(np.percentile(train_y,95)-np.percentile(train_y,5)),1e-8)
                selection=dict(subject=record['subject'],mode=mode,delay_seconds=delay,test_round=held+1,
                    training_rounds=[i+1 for i in train],chosen=chosen,inner_mse=mse)
                path=out/f'reconstruction_{mode}_{int(delay*1000)}ms_round{held+1}.joblib'
                joblib.dump(dict(model=fitted,selection=selection,sample_rate=data['fs'],target='recorded inspiration-only spirometer ADC'),path,compress=3)
                np.testing.assert_allclose(joblib.load(path)['model'].predict(xt),p,rtol=1e-12,atol=1e-12)
                checks+=len(p);bundles+=1;selections.append(selection)
                frames.append(pd.DataFrame(dict(subject=record['subject'],mode=mode,delay_seconds=delay,round=held+1,
                    time=t,word_phase=word,measured=y,predicted=p,train_span=span)))
            frame=pd.concat(frames,ignore_index=True)
            frame.to_csv(out/f'reconstruction_{mode}_{int(delay*1000)}ms_predictions.csv.gz',index=False,compression='gzip')
            for domain,q in [('all_phases',frame),('word_only',frame[frame.word_phase])]:
                y,p=q.measured.to_numpy(),q.predicted.to_numpy();error=(y-p)**2
                metrics.append(dict(subject=record['subject'],mode=mode,delay_seconds=delay,domain=domain,n=len(y),
                    r=float(np.corrcoef(y,p)[0,1]) if y.std()>1e-10 and p.std()>1e-10 else 0.,
                    r2=float(r2_score(y,p,force_finite=False)),rmse_adc=float(np.sqrt(error.mean())),
                    nrmse_train_span=float(np.sqrt(np.mean(error/q.train_span.to_numpy()**2)))))
            pd.DataFrame(metrics).to_csv(out/'reconstruction_metrics.csv',index=False)
            (out/'reconstruction_selection.json').write_text(json.dumps(selections,indent=2))
            print(record['subject'],mode,int(delay*1000),'ms reconstruction complete',flush=True)
    return dict(reconstruction_predictions_reloaded=checks,reconstruction_bundles_reloaded=bundles)


def run_subject(subject, manifest_path, output_root, task='all'):
    begin=time.monotonic()
    manifest_path=Path(manifest_path).resolve()
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    record=next(r for r in manifest['records'] if r['subject']==subject)
    record=dict(record)
    recording=Path(record['recording'])
    if not recording.is_absolute():recording=manifest_path.parent/recording
    record['recording']=str(recording.resolve())
    if not re.fullmatch(r'[A-Za-z0-9_-]+', subject):raise ValueError('Use a simple non-identifying recording ID')
    out=Path(output_root).resolve()/subject;out.mkdir(parents=True,exist_ok=True)
    path=Path(record['recording'])/'samples.csv'
    with path.open('rb') as f:before=hashlib.file_digest(f,'sha256').hexdigest()
    assert before==record['samples_sha256'],'Source samples changed since the input audit; do not reuse saved models'
    assert hashlib.sha256((path.parent/'session.json').read_bytes()).hexdigest()==record['metadata_sha256']
    with threadpool_limits(limits=1):
        verification={}
        if task in ['all','words']:verification.update(words(record,out))
        if task in ['all','reconstruction']:verification.update(reconstruction(record,out))
    with path.open('rb') as f:after=hashlib.file_digest(f,'sha256').hexdigest()
    assert after==record['samples_sha256'],'Source samples changed during evaluation'
    assert hashlib.sha256((path.parent/'session.json').read_bytes()).hexdigest()==record['metadata_sha256']
    verification.update(subject=subject,seconds=time.monotonic()-begin,source_hash_unchanged=True,complete=True)
    (out/'verification.json').write_text(json.dumps(verification,indent=2))
    print(subject,'ALL COMPLETE',round(verification['seconds'],1),'seconds',flush=True)
    return verification


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', required=True, help='Non-identifying recording ID from your local manifest')
    parser.add_argument('--manifest', type=Path, required=True, help='Private manifest; never commit this file')
    parser.add_argument('--output', type=Path, default=HERE/'outputs')
    parser.add_argument('--task', choices=['all','words','reconstruction'], default='all')
    args=parser.parse_args()
    run_subject(args.subject, args.manifest, args.output, args.task)
