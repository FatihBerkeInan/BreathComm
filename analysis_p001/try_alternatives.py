"""Exploratory expansion. All model/feature selection occurs inside whole-round folds.
This recording has already been inspected; independent session confirmation is needed.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeClassifier, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier, NearestCentroid
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import r2_score, mean_squared_error, confusion_matrix
import run_analysis as old

OUT=old.SESSION/'analysis_alternatives';OUT.mkdir(exist_ok=True)
old.OUT=OUT
warnings.filterwarnings('ignore',category=UserWarning)
def log(s):
    print(s,flush=True)
    with (OUT/'progress.log').open('a') as f:f.write(str(s)+'\n')

REG_NAMES=['ridge1','ridge100','ridge10000','boost_original','extra_trees','random_forest','boost_deeper','neighbors','rbf_kernel']
def reg_model(name):
    if name.startswith('ridge'):m=Ridge(alpha=float(name[5:]))
    elif name=='boost_original':m=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=7,max_depth=3,min_samples_leaf=40,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=3)
    elif name=='extra_trees':m=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,max_features=.7,n_jobs=1,random_state=31)
    elif name=='random_forest':m=RandomForestRegressor(n_estimators=80,min_samples_leaf=8,max_features=.7,n_jobs=1,random_state=31)
    elif name=='boost_deeper':m=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,max_depth=5,min_samples_leaf=30,l2_regularization=20,learning_rate=.05,early_stopping=False,random_state=31)
    elif name=='neighbors':m=KNeighborsRegressor(n_neighbors=25,weights='distance')
    else:m=make_pipeline(Nystroem(gamma=.008,n_components=200,random_state=31),Ridge(alpha=10))
    return make_pipeline(StandardScaler(),m)

def run_reg(rounds):
    cache={}; rows=[];folds=[];predictions=[]
    def predict(train,test,modal,name):
        key=(tuple(train),test,modal,name)
        if key not in cache:
            x=np.vstack([rounds[i]['X'][modal] for i in train]);y=np.concatenate([rounds[i]['y'] for i in train])
            cache[key]=np.maximum(reg_model(name).fit(x,y).predict(rounds[test]['X'][modal]),0)
        return cache[key]
    for modal,inputs in enumerate(old.MODALITIES):
        yy=[];pp=[]
        for held in range(3):
            train=[i for i in range(3) if i!=held]
            errors=[]
            for name in REG_NAMES:
                errors.append(np.mean([mean_squared_error(rounds[v]['y'],predict([i for i in train if i!=v],v,modal,name)) for v in train]))
            choice=REG_NAMES[int(np.argmin(errors))];p=predict(train,held,modal,choice);y=rounds[held]['y']
            yy.extend(y);pp.extend(p)
            folds.append(dict(inputs=inputs,test_round=held+1,model=choice,r2=r2_score(y,p),r=np.corrcoef(y,p)[0,1],rmse=np.sqrt(mean_squared_error(y,p))))
            predictions.append(pd.DataFrame(dict(inputs=inputs,test_round=held+1,source_time_s=rounds[held]['t'],measured=y,predicted=p)))
            log('Reconstruction '+str(folds[-1]))
        rows.append(dict(inputs=inputs,r2=r2_score(yy,pp),r=np.corrcoef(yy,pp)[0,1],rmse=np.sqrt(mean_squared_error(yy,pp))))
    pd.DataFrame(rows).to_csv(OUT/'reconstruction_metrics.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'reconstruction_folds.csv',index=False)
    pd.concat(predictions).to_csv(OUT/'reconstruction_predictions.csv',index=False)
    return rows,folds

def signal_features(v):
    """Shape, spectrum, event timing. Only samples within known word window."""
    v=np.asarray(v);n,c=v.shape;t=np.linspace(0,1,n)
    z=(v-v.mean(0))/(v.std(0)+1e-8)
    shape=np.vstack([np.interp(np.linspace(0,1,48),t,z[:,j]) for j in range(c)]).ravel()
    summary=[];timing=[]
    for j in range(c):
        x=v[:,j];q=z[:,j]
        summary.extend([x.mean(),x.std(),*np.percentile(x,[5,25,50,75,95]),np.mean(np.abs(np.diff(x)))])
        # Relative power and autocorrelation describe repetition without clock/order inputs.
        f,p=signal.periodogram(q,fs=20)
        summary.extend([p[(f>=a)&(f<b)].sum()/(p.sum()+1e-8) for a,b in [(0,.25),(.25,.5),(.5,1),(1,2),(2,5),(5,10.1)]])
        summary.extend([np.mean(q[:-k]*q[k:]) for k in (5,10,20,30,40,60) if k<n])
        smooth=signal.savgol_filter(q,11,2)
        peaks,props=signal.find_peaks(smooth,prominence=.6,distance=10)
        top=peaks[np.argsort(props['prominences'])[-3:]] if len(peaks) else np.array([],int)
        top=np.sort(top)
        timing.extend([len(peaks),*np.pad(top/max(n-1,1),(0,3-len(top)),constant_values=-1)])
        timing.extend(np.pad(smooth[top],(0,3-len(top)),constant_values=0))
        positive=np.maximum(q,0);cdf=np.cumsum(positive)/(positive.sum()+1e-8)
        timing.extend([np.searchsorted(cdf,pct)/n for pct in (.1,.25,.5,.75,.9)])
    return dict(shape=shape,summary=np.array(summary),timing=np.array(timing),all=np.r_[shape,summary,timing])

CLASS_NAMES=['centroid','ridge.1','ridge10','ridge1000','nearest','svm.1','svm1','svm10','logistic','extra_trees']
def class_model(name):
    if name=='centroid':m=NearestCentroid()
    elif name.startswith('ridge'):m=RidgeClassifier(alpha=float(name[5:]))
    elif name=='nearest':m=KNeighborsClassifier(1)
    elif name.startswith('svm'):m=SVC(C=float(name[3:]),kernel='rbf',gamma='scale')
    elif name=='lda':m=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    elif name=='logistic':m=LogisticRegression(C=.1,max_iter=1000)
    else:m=ExtraTreesClassifier(n_estimators=100,max_features=.7,random_state=31,n_jobs=1)
    return make_pipeline(StandardScaler(),m)

def prepare_trials():
    df=pd.read_csv(old.SESSION/'samples.csv',low_memory=False);t=df.source_time_s.to_numpy();fs=(len(t)-1)/(t[-1]-t[0]);step=round(fs/20)
    result=[]
    for g in (1,2,3):
        ranges=[r for r in old.META['ranges'] if r.get('round')==g]
        a=df[(df.source_time_s>=min(r['start_source_s'] for r in ranges))&(df.source_time_s<max(r['end_source_s'] for r in ranges))]
        tx=a.source_time_s.to_numpy();belt=a.resp_belt.to_numpy();emg=a.emg.to_numpy()
        low=old.causal_filter(belt,fs,3,'lowpass');hp=old.causal_filter(low,fs,.03,'highpass',2)
        derivative=old.trailing_mean(np.r_[0,np.diff(low)]*fs,round(fs*.1))
        envelopes=[]
        for band in ([20,450],[20,80],[80,200],[200,450]):
            bp=old.causal_filter(emg,fs,band,'bandpass',4)
            for window in (.1,.4):envelopes.append(np.log1p(np.sqrt(np.maximum(old.trailing_mean(bp**2,round(fs*window)),0))))
        n=len(a)//step
        def bins(x):return x[:n*step].reshape((n,step)+x.shape[1:]).mean(1)
        bt=tx[step-1:n*step:step];B=bins(np.column_stack([hp,derivative]));E=bins(np.column_stack(envelopes))
        for r in ranges:
            if r['phase']!='word':continue
            keep=(bt>=r['start_source_s'])&(bt<r['end_source_s'])
            # Rectified derivative adds a rough inspiratory-flow proxy without using spirometry.
            b=B[keep];b=np.column_stack([b,np.maximum(b[:,1],0)])
            bf=signal_features(b);ef=signal_features(E[keep]);feature={}
            for k in bf:
                feature['Respiratory belt|'+k]=bf[k];feature['EMG|'+k]=ef[k];feature['Belt + EMG|'+k]=np.r_[bf[k],ef[k]]
            result.append(dict(round=g,word=r['word'],position=r['position'],start=r['start_source_s'],end=r['end_source_s'],features=feature))
    return result

def reconstructed_features(rounds,trials,train,test,modal):
    """Cross-fit training reconstructions; never access test spirometry for mapping.
    For a single training round, use guarded time blocks. With two rounds, leave
    one training round out. Fixed ridge mapping, no test-target-based selection.
    """
    train_groups=sorted(set(trials[i]['round']-1 for i in train));out={}
    for g in train_groups:
        r=rounds[g];x=r['X'][modal];y=r['y'];p=np.zeros(len(y))
        other=[h for h in train_groups if h!=g]
        if other:
            model=reg_model('ridge100').fit(np.vstack([rounds[h]['X'][modal] for h in other]),np.concatenate([rounds[h]['y'] for h in other]))
            p=np.maximum(model.predict(x),0)
        else:
            for block in np.array_split(np.arange(len(y)),4):
                good=(np.arange(len(y))<block[0]-60)|(np.arange(len(y))>block[-1]+60)
                p[block]=np.maximum(reg_model('ridge100').fit(x[good],y[good]).predict(x[block]),0)
        out[g]=p
    model=reg_model('ridge100').fit(np.vstack([rounds[g]['X'][modal] for g in train_groups]),np.concatenate([rounds[g]['y'] for g in train_groups]))
    for g in sorted(set(trials[i]['round']-1 for i in test)):out[g]=np.maximum(model.predict(rounds[g]['X'][modal]),0)
    def features(ix):
        f=[]
        for i in ix:
            tr=trials[i];g=tr['round']-1;t=rounds[g]['t'];v=out[g][(t>=tr['start'])&(t<tr['end'])]
            f.append(signal_features(v[:,None])['all'])
        return np.vstack(f)
    return features(train),features(test)

def run_class(rounds,old_trials,trials):
    labels=np.array([old.WORDS.index(r['word']) for r in trials]);groups=np.array([r['round'] for r in trials]);cache={};pipeline_cache={}
    features={key:np.vstack([r['features'][key] for r in trials]) for key in trials[0]['features']}
    for modal,inputs in enumerate(old.MODALITIES):features[inputs+'|original']=np.vstack([r['features'][modal] for r in old_trials])
    candidates=[(key,name) for key in features for name in CLASS_NAMES]
    candidates += [(inputs+'|reconstructed_spiro',name) for inputs in old.MODALITIES for name in ('centroid','ridge10','svm1')]
    def predict(train,test,candidate):
        key,name=candidate;cachekey=(tuple(train),tuple(test),key,name)
        if cachekey not in cache:
            if key.endswith('|reconstructed_spiro'):
                modal=old.MODALITIES.index(key.split('|')[0]);pk=(tuple(train),tuple(test),modal)
                if pk not in pipeline_cache:pipeline_cache[pk]=reconstructed_features(rounds,trials,train,test,modal)
                x,xt=pipeline_cache[pk]
            else:x=features[key][train];xt=features[key][test]
            cache[cachekey]=class_model(name).fit(x,labels[train]).predict(xt)
        return cache[cachekey]
    all_oof=np.empty((len(candidates),24),int);selection_rows=[];selected={m:np.zeros(24,int) for m in old.MODALITIES+['Any inputs']}
    for held in (1,2,3):
        train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held);scores=[]
        for ci,candidate in enumerate(candidates):
            score=0
            for inner in sorted(set(groups[train])):
                it=train[groups[train]!=inner];iv=train[groups[train]==inner]
                score+=(predict(it,iv,candidate)==labels[iv]).sum()
            scores.append(score);all_oof[ci,test]=predict(train,test,candidate)
        for inputs in selected:
            allowed=[i for i,c in enumerate(candidates) if inputs=='Any inputs' or c[0].split('|')[0]==inputs]
            best=max(allowed,key=lambda i:scores[i]);p=all_oof[best,test];selected[inputs][test]=p
            row=dict(inputs=inputs,test_round=held,features=candidates[best][0],model=candidates[best][1],inner_correct=int(scores[best]),inner_n=16,correct=int((p==labels[test]).sum()),n=8)
            selection_rows.append(row);log('Word selection '+str(row))
    rows=[];predrows=[]
    for inputs,p in selected.items():
        rows.append(dict(inputs=inputs,correct=int((p==labels).sum()),n=24,accuracy_percent=float((p==labels).mean()*100),confusion=confusion_matrix(labels,p,labels=np.arange(8)).tolist()))
        for i,tr in enumerate(trials):predrows.append(dict(inputs=inputs,round=tr['round'],position=tr['position'],actual=tr['word'],predicted=old.WORDS[p[i]],correct=bool(p[i]==labels[i])))
    # Candidate results are explicitly exploratory, not independent model selection evidence.
    catalog=[dict(features=c[0],model=c[1],correct=int((p==labels).sum()),accuracy_percent=float((p==labels).mean()*100)) for c,p in zip(candidates,all_oof)]
    pd.DataFrame(catalog).sort_values('correct',ascending=False).to_csv(OUT/'exploratory_candidate_scores.csv',index=False)
    candidate_rows=[]
    for (key,name),p in zip(candidates,all_oof):
        for i,tr in enumerate(trials):candidate_rows.append(dict(features=key,model=name,round=tr['round'],position=tr['position'],actual=tr['word'],predicted=old.WORDS[p[i]],correct=bool(p[i]==labels[i])))
    pd.DataFrame(candidate_rows).to_csv(OUT/'all_candidate_word_predictions.csv',index=False)
    # Freeze the top post-hoc direct candidate for a future untouched recording.
    best=int(np.argmax([(p==labels).sum() for p in all_oof]));key,name=candidates[best]
    if key in features:
        import joblib, hashlib
        model=class_model(name).fit(features[key],labels)
        artifact=OUT/'frozen_word_candidate.joblib';joblib.dump(dict(model=model,words=old.WORDS,feature_key=key,classifier=name),artifact)
        manifest=dict(selected_posthoc=True,selection_session=old.SESSION.name,feature_key=key,classifier=name,exploratory_correct=int((all_oof[best]==labels).sum()),n=24,
            sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),next_validation='Run this frozen procedure on an untouched new recording. Do not tune on the new test data. Full window boundaries must be known.',training='All 24 presentations used in final frozen fit; reported scores above come from separate held-out-round fits, not this final fitted model.')
        (OUT/'frozen_candidate_manifest.json').write_text(json.dumps(manifest,indent=2))
    pd.DataFrame(selection_rows).to_csv(OUT/'word_selection_folds.csv',index=False)
    pd.DataFrame(predrows).to_csv(OUT/'word_predictions.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if k!='confusion'} for r in rows]).to_csv(OUT/'word_metrics.csv',index=False)
    return rows,selection_rows,len(candidates)

def main():
    (OUT/'progress.log').write_text('');begin=time.monotonic();log('Preparing causal sensor features')
    rounds,trials0,fs=old.preprocess();trials=prepare_trials()
    assert [(r['round'],r['word']) for r in trials]==[(r['round'],r['word']) for r in trials0]
    import sys
    if '--reuse-reconstruction' in sys.argv:
        reg=pd.read_csv(OUT/'reconstruction_metrics.csv').to_dict('records');regfold=pd.read_csv(OUT/'reconstruction_folds.csv').to_dict('records');log('Reused completed reconstruction fits; classification rerun')
    else:reg,regfold=run_reg(rounds)
    cl,clfold,n=run_class(rounds,trials0,trials)
    result=dict(subject='P001',session=old.SESSION.name,reconstruction=reg,reconstruction_folds=regfold,classification=cl,classification_folds=clfold,n_classification_candidates=n,regression_models=REG_NAMES,
      validation='Nested whole-round holdout. Model/features/input choice use only inner training rounds. Entire recording previously examined: all results exploratory; require untouched new-session validation.',
      pipeline='Ridge100 mapping to spirometer learned only from training-round spirometry. Training reconstructions cross-fit by round, or four guarded temporal blocks when only one training round is available. 3-second guards. No test spirometry is supplied to word classifier.',
      scope='Eight known pre-segmented word presentations per round, three rounds, one participant. No target waveform, word order, absolute clock, or round number as predictive features. No new permutation significance claimed for expanded search.',elapsed_seconds=time.monotonic()-begin)
    (OUT/'results.json').write_text(json.dumps(result,indent=2));log('FINISHED '+json.dumps(reg)+' '+json.dumps([{k:v for k,v in r.items() if k!='confusion'} for r in cl]))
if __name__=='__main__':main()
