"""P001-only exploratory analysis with entire rounds held out.
No target waveform, timestamps, phase labels, trial order, or word IDs enter features.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal as ss
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score,mean_squared_error,roc_auc_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
SESSION=ROOT/'word_rounds_data/P001/session_20261020_231037_227334'
OUT=SESSION/'analysis_ml';OUT.mkdir(exist_ok=True)
META=json.loads((SESSION/'session.json').read_text())
WORDS=['YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM']
MODALITIES=['Respiratory belt','EMG','Belt + EMG']
LAG_SECONDS=np.array([0,.1,.25,.5,.75,1,1.5,2,2.5,3.])
RNG=np.random.default_rng(20261021)

def log(message):
    print(message,flush=True)
    with (OUT/'progress.log').open('a') as f:f.write(message+'\n')

def causal_filter(x,fs,cutoffs,btype,order=3):
    sos=ss.butter(order,cutoffs,btype=btype,fs=fs,output='sos')
    return ss.sosfilt(sos,x,zi=ss.sosfilt_zi(sos)*x[0])[0]

def trailing_mean(x,n):return ss.lfilter(np.ones(n)/n,[1.],x)

def standard_shape(x):
    x=x-np.mean(x,axis=0)
    return x/(np.std(x,axis=0)+1e-8)

def preprocess():
    df=pd.read_csv(SESSION/'samples.csv',low_memory=False)
    t=df.source_time_s.to_numpy();fs=(len(t)-1)/(t[-1]-t[0]);step=round(fs/20)
    rounds=[];trials=[]
    for round_id in (1,2,3):
        ranges=[r for r in META['ranges'] if r.get('round')==round_id]
        start=min(r['start_source_s'] for r in ranges);end=max(r['end_source_s'] for r in ranges)
        a=df[(df.source_time_s>=start)&(df.source_time_s<end)]
        tx=a.source_time_s.to_numpy();belt=a.resp_belt.to_numpy();emg=a.emg.to_numpy()
        low=causal_filter(belt,fs,5,'lowpass')
        hp=causal_filter(low,fs,.03,'highpass',2)
        derivative=trailing_mean(np.r_[0,np.diff(low)]*fs,max(1,round(fs*.05)))
        mean=trailing_mean(hp,round(fs));var=np.maximum(trailing_mean(hp**2,round(fs))-mean**2,0)
        belt_features=np.column_stack([low,hp,derivative,np.sqrt(var)])
        emgbp=causal_filter(emg,fs,[20,450],'bandpass',4)
        envelopes=[np.log1p(np.sqrt(np.maximum(trailing_mean(emgbp**2,round(fs*w)),0))) for w in (.1,.3,1.)]
        for band in ([20,80],[80,200],[200,450]):
            bp=causal_filter(emg,fs,band,'bandpass',3)
            envelopes.append(np.log1p(np.sqrt(np.maximum(trailing_mean(bp**2,round(fs*.2)),0))))
        emg_features=np.column_stack(envelopes)
        n=len(a)//step
        def bins(x):return x[:n*step].reshape((n,step)+x.shape[1:]).mean(axis=1)
        bt=tx[step-1:n*step:step]
        B=bins(belt_features);E=bins(emg_features);Y=bins(a.spiro_signal.to_numpy())
        bases=[B,E,np.column_stack([B,E])]
        X=[];lags=np.rint(LAG_SECONDS*fs/step).astype(int)
        keep=np.arange(n)>=max(lags.max(),round(4*fs/step))
        for base in bases:
            X.append(np.hstack([base[np.maximum(np.arange(n)-lag,0)] for lag in lags])[keep])
        rounds.append(dict(round=round_id,t=bt[keep],y=Y[keep],X=X))
        for r in [r for r in ranges if r['phase']=='word']:
            m=(bt>=r['start_source_s'])&(bt<r['end_source_s'])
            # Fixed-size sequences; full presentation is observed before classification.
            phase=(bt[m]-r['start_source_s'])/(r['end_source_s']-r['start_source_s'])
            series=[];vectors=[]
            for values in (B[m][:,[1,2]],E[m]):
                shape=standard_shape(values)
                seq=np.column_stack([np.interp(np.linspace(0,1,32),phase,shape[:,j]) for j in range(shape.shape[1])])
                stats=np.r_[np.std(values,axis=0),np.percentile(values,95,axis=0)-np.percentile(values,5,axis=0)]
                if values.shape[1]==6:stats=np.r_[stats,np.mean(values,axis=0)]
                vectors.append(np.r_[seq.ravel(),stats]);series.append(seq)
            trials.append(dict(round=round_id,word=r['word'],position=r['position'],
                features=[vectors[0],vectors[1],np.r_[vectors[0],vectors[1]]],
                series=[series[0]/np.sqrt(2),series[1]/np.sqrt(6),
                        np.column_stack([series[0]/np.sqrt(4),series[1]/np.sqrt(12)])]))
        log(f'Prepared round {round_id}: {keep.sum()} regression samples; 8 word trials')
    return rounds,trials,fs

REG_CANDIDATES=[('ridge',1.),('ridge',100.),('ridge',10000.),('boosted_trees',None)]

def reg_fit_predict(x,y,xt,candidate):
    scaler=StandardScaler().fit(x);x=scaler.transform(x);xt=scaler.transform(xt)
    if candidate[0]=='ridge':model=Ridge(alpha=candidate[1])
    else:model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=7,max_depth=3,
                min_samples_leaf=40,l2_regularization=10.,learning_rate=.05,early_stopping=False,random_state=3)
    model.fit(x,y)
    return np.maximum(model.predict(xt),0)

def reconstruction(rounds):
    metrics=[];fold_metrics=[];pred_frames=[]
    for modal,name in enumerate(MODALITIES):
        all_y=[];all_p=[];all_constant=[]
        for held in range(3):
            tr=[i for i in range(3) if i!=held]
            inner_errors=[]
            for candidate in REG_CANDIDATES:
                errors=[]
                for va in tr:
                    train=next(i for i in tr if i!=va)
                    p=reg_fit_predict(rounds[train]['X'][modal],rounds[train]['y'],rounds[va]['X'][modal],candidate)
                    errors.append(mean_squared_error(rounds[va]['y'],p))
                inner_errors.append(float(np.mean(errors)))
            chosen=REG_CANDIDATES[int(np.argmin(inner_errors))]
            x=np.vstack([rounds[i]['X'][modal] for i in tr]);y=np.concatenate([rounds[i]['y'] for i in tr])
            p=reg_fit_predict(x,y,rounds[held]['X'][modal],chosen);truth=rounds[held]['y']
            corr=float(np.corrcoef(truth,p)[0,1]) if p.std()>1e-10 else 0.
            threshold=.15*np.percentile(y,95)
            row=dict(inputs=name,test_round=held+1,selected_model=str(chosen),r=corr,r2=float(r2_score(truth,p)),
                rmse=float(np.sqrt(mean_squared_error(truth,p))),inspiration_auc=float(roc_auc_score(truth>threshold,p)))
            fold_metrics.append(row);log('Reconstruction '+json.dumps(row))
            all_y.append(truth);all_p.append(p);all_constant.append(np.full_like(truth,y.mean()))
            pred_frames.append(pd.DataFrame(dict(inputs=name,test_round=held+1,source_time_s=rounds[held]['t'],
                                                 spirometer=truth,prediction=p,constant_prediction=y.mean())))
        yy=np.concatenate(all_y);pp=np.concatenate(all_p);cc=np.concatenate(all_constant)
        span=float(np.percentile(yy,95)-np.percentile(yy,5))
        metrics.append(dict(inputs=name,r=float(np.corrcoef(yy,pp)[0,1]),r2=float(r2_score(yy,pp)),
            rmse_adc=float(np.sqrt(mean_squared_error(yy,pp))),nrmse_percent=float(np.sqrt(mean_squared_error(yy,pp))/span*100),
            rmse_improvement_vs_constant_percent=float((1-np.sqrt(mean_squared_error(yy,pp)/mean_squared_error(yy,cc)))*100),
            mean_inspiration_auc=float(np.mean([r['inspiration_auc'] for r in fold_metrics if r['inputs']==name]))))
    pd.DataFrame(metrics).to_csv(OUT/'reconstruction_metrics.csv',index=False)
    pd.DataFrame(fold_metrics).to_csv(OUT/'reconstruction_by_round.csv',index=False)
    pd.concat(pred_frames).to_csv(OUT/'reconstruction_heldout_predictions.csv',index=False)
    return metrics,fold_metrics

CLASS_CANDIDATES=['centroid','ridge_10','dtw','ridge_0.1','ridge_1000','1nn']

def dtw_distance(a,b,window=6):
    n=len(a);cost=((a[:,None,:]-b[None,:,:])**2).sum(axis=2)
    d=np.full((n+1,n+1),np.inf);d[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-window),min(n,i+window)+1):
            d[i,j]=cost[i-1,j-1]+min(d[i-1,j],d[i,j-1],d[i-1,j-1])
    return float(d[n,n]/(2*n))

def classification(trials,permutations=5000):
    groups=np.array([r['round'] for r in trials]);labels=np.array([WORDS.index(r['word']) for r in trials])
    perm=np.tile(labels,(permutations+1,1))
    for p in range(1,permutations+1):
        for g in (1,2,3):
            ix=np.flatnonzero(groups==g);perm[p,ix]=RNG.permutation(labels[ix])
    onehot=np.eye(8)[perm]
    scores=[];fold_rows=[];trial_rows=[];null_counts=[];matrices={}
    for modal,name in enumerate(MODALITIES):
        features=np.vstack([r['features'][modal] for r in trials])
        distances=np.zeros((24,24))
        for i in range(24):
            for j in range(i):
                distances[i,j]=distances[j,i]=dtw_distance(trials[i]['series'][modal],trials[j]['series'][modal])
        def all_predictions(train,test):
            scale=StandardScaler().fit(features[train]);x=scale.transform(features[train]);xt=scale.transform(features[test])
            k=x@x.T;cross=xt@x.T
            yt=onehot[:,train,:];count=yt.sum(axis=1)
            pred=[]
            for candidate in CLASS_CANDIDATES:
                if candidate=='dtw':
                    nearest=train[np.argmin(distances[np.ix_(test,train)],axis=1)]
                    pred.append(perm[:,nearest])
                elif candidate=='1nn':
                    sq=((xt[:,None,:]-x[None,:,:])**2).sum(axis=2)
                    nearest=train[np.argmin(sq,axis=1)];pred.append(perm[:,nearest])
                elif candidate=='centroid':
                    classnorm=np.einsum('pnc,nm,pmc->pc',yt,k,yt,optimize=True)/(count**2)
                    value=2*np.einsum('ij,pjc->pic',cross,yt,optimize=True)/count[:,None,:]-classnorm[:,None,:]
                    pred.append(value.argmax(axis=2))
                else:
                    alpha=float(candidate.split('_')[1])
                    operator=np.linalg.solve(k+alpha*np.eye(len(train)),cross.T).T
                    value=np.einsum('ij,pjc->pic',operator,yt,optimize=True)
                    pred.append(value.argmax(axis=2))
            return np.stack(pred,axis=1)
        oof=np.full_like(perm,-1)
        for held in (1,2,3):
            train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
            inner_correct=np.zeros((permutations+1,len(CLASS_CANDIDATES)))
            for inner_held in sorted(set(groups[train])):
                itr=train[groups[train]!=inner_held];iva=train[groups[train]==inner_held]
                ip=all_predictions(itr,iva)
                inner_correct+=(ip==perm[:,None,iva]).sum(axis=2)
            chosen=inner_correct.argmax(axis=1)
            op=all_predictions(train,test)
            selected=op[np.arange(permutations+1),chosen,:]
            oof[:,test]=selected
            fold_rows.append(dict(inputs=name,test_round=held,selected_model=CLASS_CANDIDATES[chosen[0]],correct=int((selected[0]==labels[test]).sum()),n=8))
        counts=(oof==perm).sum(axis=1);null_counts.append(counts[1:])
        pvalue=float((1+np.sum(counts[1:]>=counts[0]))/(permutations+1))
        scores.append(dict(inputs=name,correct=int(counts[0]),n=24,accuracy_percent=float(counts[0]/24*100),
                           chance_percent=12.5,permutation_p=pvalue,mean_null_accuracy_percent=float(counts[1:].mean()/24*100)))
        matrices[name]=confusion_matrix(labels,oof[0],labels=np.arange(8)).tolist()
        for i,r in enumerate(trials):trial_rows.append(dict(inputs=name,round=r['round'],position=r['position'],actual=r['word'],predicted=WORDS[oof[0,i]],correct=bool(labels[i]==oof[0,i])))
        log('Word recognition '+json.dumps(scores[-1]))
    max_null=np.max(np.vstack(null_counts),axis=0)
    for row in scores:
        row['permutation_p_familywise']=float((1+np.sum(max_null>=row['correct']))/(permutations+1))
    pd.DataFrame(scores).to_csv(OUT/'word_accuracy.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(OUT/'word_accuracy_by_round.csv',index=False)
    pd.DataFrame(trial_rows).to_csv(OUT/'word_trial_predictions.csv',index=False)
    np.savez_compressed(OUT/'classification_permutation_null.npz',counts=np.vstack(null_counts))
    return scores,fold_rows,matrices


def main():
    (OUT/'progress.log').write_text('')
    begin=time.monotonic();log('Starting strict whole-round analysis')
    rounds,trials,fs=preprocess()
    reconstruction_metrics,reconstruction_folds=reconstruction(rounds)
    classification_metrics,classification_folds,matrices=classification(trials)
    result=dict(subject='P001',session=SESSION.name,n_word_trials=24,n_words=8,examples_per_word=3,
        sampling_rate_hz=fs,model_rate_hz=20.,split='Outer leave-one-round-out; inner leave-one-training-round-out model selection',
        reconstruction_target='Recorded inspiration-only spirometer signal in ADC counts; not volume or expiration',
        reconstruction_models=REG_CANDIDATES,reconstruction_lags_s=LAG_SECONDS.tolist(),
        preprocessing='Causal filters; each round initialized separately; training-only standardization; first 4 s excluded from regression',
        classification_models=CLASS_CANDIDATES,classification_permutations=5000,
        classification_scope='Known, pre-segmented 12-second word presentations; all features derived from input sensors, with no target, word order, or clock features',
        reconstruction=reconstruction_metrics,reconstruction_by_round=reconstruction_folds,
        classification=classification_metrics,classification_by_round=classification_folds,confusion_matrices=matrices,
        words=WORDS,elapsed_seconds=time.monotonic()-begin)
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    log('COMPLETE '+json.dumps(result['reconstruction'])+' '+json.dumps(result['classification']))

if __name__=='__main__':main()
