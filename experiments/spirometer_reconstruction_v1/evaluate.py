"""Nested whole-round regression; select all settings using training rounds only."""
from pathlib import Path
import argparse,json,time,hashlib
import offline_guard
import numpy as np,pandas as pd,joblib
from sklearn.metrics import r2_score,mean_squared_error,roc_auc_score
from threadpoolctl import threadpool_limits
from pipeline import prepare,view,Regressor,BASELINE,NEW

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run(subject,mode,delay=0.):
    start=time.monotonic();cohort=json.loads((ROOT/'analysis_cohort.json').read_text())
    if subject=='P001_historical':folder=ROOT/'word_rounds_data/P001/session_20261027_102422_191698'
    else:
        assert subject in cohort['included_subjects'];folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
    cache_path=HERE/'cache'/f'{subject}.joblib'
    if cache_path.exists():data=joblib.load(cache_path)
    else:data=prepare(folder);joblib.dump(data,cache_path)
    rounds=data['rounds'];names=BASELINE+NEW if not delay else ['rich_hgb','rich_deeper','rich_hurdle']
    outputs=[];selection=[];models={};cache={}
    def fit_predict(train,test,name):
        key=tuple(train),test,name
        if key not in cache:
            arrays=[view(rounds[i],mode,name,delay) for i in train];X=np.vstack([a[0] for a in arrays]);y=np.concatenate([a[1] for a in arrays]);xt,yt,t,word=view(rounds[test],mode,name,delay)
            model=Regressor(name).fit(X,y);prediction=model.predict(xt);cache[key]=prediction
            if len(train)==2:models[(test,name)]=model
        return cache[key]
    for held in range(3):
        train=[i for i in range(3) if i!=held];errors={}
        for name in names:
            squared=[]
            for validation in train:
                p=fit_predict([i for i in train if i!=validation],validation,name);truth=view(rounds[validation],mode,name,delay)[1];squared.append(mean_squared_error(truth,p))
            errors[name]=float(np.mean(squared))
        chosen=min(errors,key=errors.get);baseline=min(BASELINE,key=errors.get) if not delay else None
        # Conservative replacement: require a 5% training-validation MSE reduction.
        conservative=chosen if delay or errors[chosen]<.95*errors[baseline] else baseline
        selection.append(dict(subject=subject,mode=mode,held_round=held+1,delay_seconds=delay,baseline=baseline,chosen=chosen,conservative=conservative,inner_mse=errors,training_rounds=[i+1 for i in train]))
        for name in names:fit_predict(train,held,name)
        targets={'selected':chosen,'conservative':conservative}
        if baseline:targets['baseline']=baseline
        targets.update({name:name for name in names})
        training_y=np.concatenate([view(rounds[i],mode,chosen,delay)[1] for i in train]);span=max(float(np.percentile(training_y,95)-np.percentile(training_y,5)),1e-8);threshold=max(1e-6,.15*np.percentile(training_y,95))
        for procedure,name in targets.items():
            p=fit_predict(train,held,name);_,y,t,word=view(rounds[held],mode,name,delay)
            outputs.append(pd.DataFrame(dict(subject=subject,mode=mode,delay_seconds=delay,round=held+1,procedure=procedure,time=t,word_phase=word,measured=y,predicted=p,train_span=span,active_threshold=threshold)))
        print(subject,mode,'delay',delay,'round',held+1,'complete',round(time.monotonic()-start,1),flush=True)
    tag=f'{subject}_{mode}'+(f'_delay{int(delay*1000)}' if delay else '')
    predictions=pd.concat(outputs,ignore_index=True);predictions.to_csv(HERE/'results'/f'{tag}_predictions.csv.gz',index=False,compression='gzip')
    (HERE/'results'/f'{tag}_selection.json').write_text(json.dumps(selection,indent=2));metrics=[]
    for procedure,q in predictions.groupby('procedure'):
        truth=q.measured.to_numpy();p=q.predicted.to_numpy();rmse=np.sqrt(np.mean((truth-p)**2));r=np.corrcoef(truth,p)[0,1] if np.std(p)>1e-10 else 0.
        active=truth>q.active_threshold.to_numpy();auc=roc_auc_score(active,p) if len(np.unique(active))==2 else None
        metrics.append(dict(subject=subject,mode=mode,delay_seconds=delay,procedure=procedure,n=len(q),r=float(r),r2=float(r2_score(truth,p)),rmse_adc=float(rmse),nrmse_train_span=float(np.sqrt(np.mean(((truth-p)/q.train_span.to_numpy())**2))),inspiration_auc=auc,word_r2=float(r2_score(truth[q.word_phase],p[q.word_phase]))))
    pd.DataFrame(metrics).to_csv(HERE/'results'/f'{tag}_metrics.csv',index=False)
    # Save only evaluated baseline/selected outer models, not every fitted candidate.
    for held,item in enumerate(selection):
        for key in ['baseline','chosen','conservative']:
            name=item[key]
            if name is not None:joblib.dump(dict(model=models[held,name],subject=subject,mode=mode,training_rounds=item['training_rounds'],held_out_round=held+1,delay_seconds=delay,algorithm=name),HERE/'models'/f'{tag}_round{held+1}_{key}.joblib')
    print(pd.DataFrame(metrics).query("procedure in ['baseline','selected','conservative']").to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',required=True);p.add_argument('--mode',choices=['belt','emg','combined'],default='belt');p.add_argument('--delay',type=float,choices=[0,.25,.5],default=0);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.subject,a.mode,a.delay)
