"""Controlled belt-only point-count comparison with whole-round nested validation.

Only the number of interpolated shape points changes. Channels, causal filters,
20 Hz binning, per-window normalization, four amplitude statistics, and known word
windows are identical to the original 32-point belt representation. No EMG read.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SESSION=ROOT/'word_rounds_data/P001/session_20261020_231037_227334'
POINT_COUNTS=(8,16,24,32,48,64,96)
# Original classifier order, including its deterministic tie preference.
MODELS=('centroid','ridge_10','dtw','ridge_0.1','ridge_1000','1nn')
WORDS=('YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM')


def causal_filter(x,fs,cutoff,kind,order=3):
    sos=signal.butter(order,cutoff,btype=kind,fs=fs,output='sos')
    return signal.sosfilt(sos,x,zi=signal.sosfilt_zi(sos)*x[0])[0]


def encode_window(phase,values,n_points):
    shape=(values-values.mean(0))/(values.std(0)+1e-8)
    seq=np.column_stack([np.interp(np.linspace(0,1,n_points),phase,shape[:,j]) for j in range(2)])
    stats=np.r_[values.std(0),np.percentile(values,95,axis=0)-np.percentile(values,5,axis=0)]
    return np.r_[seq.ravel(),stats],seq/np.sqrt(2)


def load_trials(session):
    meta=json.loads((session/'session.json').read_text())
    df=pd.read_csv(session/'samples.csv',usecols=['source_time_s','resp_belt'])
    t=df.source_time_s.to_numpy();fs=(len(t)-1)/(t[-1]-t[0]);step=round(fs/20)
    trials=[]
    for group in (1,2,3):
        ranges=[r for r in meta['ranges'] if r.get('round')==group]
        start=min(r['start_source_s'] for r in ranges);end=max(r['end_source_s'] for r in ranges)
        a=df[(df.source_time_s>=start)&(df.source_time_s<end)]
        tx=a.source_time_s.to_numpy();belt=a.resp_belt.to_numpy()
        low=causal_filter(belt,fs,5,'lowpass')
        hp=causal_filter(low,fs,.03,'highpass',2)
        width=max(1,round(fs*.05))
        derivative=signal.lfilter(np.ones(width)/width,[1.],np.r_[0,np.diff(low)]*fs)
        n=len(a)//step
        B=np.column_stack([hp,derivative])[:n*step].reshape(n,step,2).mean(1)
        bt=tx[step-1:n*step:step]
        for r in ranges:
            if r['phase']!='word':continue
            mask=(bt>=r['start_source_s'])&(bt<r['end_source_s'])
            phase=(bt[mask]-r['start_source_s'])/(r['end_source_s']-r['start_source_s'])
            trial=dict(round=group,position=r['position'],word=r['word'],values=B[mask],phase=phase,
                       features={},series={})
            for count in POINT_COUNTS:
                trial['features'][count],trial['series'][count]=encode_window(phase,B[mask],count)
            trials.append(trial)
    return trials,fs


def dtw(a,b):
    n=len(a)
    # Preserve the original allowed time-warp fraction: 6/32 of the window.
    window=max(1,round(n*6/32))
    cost=((a[:,None,:]-b[None,:,:])**2).sum(2)
    d=np.full((n+1,n+1),np.inf);d[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-window),min(n,i+window)+1):
            d[i,j]=cost[i-1,j-1]+min(d[i-1,j],d[i,j-1],d[i-1,j-1])
    return d[n,n]/(2*n)


def evaluate(trials,out,session=SESSION):
    groups=np.array([t['round'] for t in trials]);y=np.array([WORDS.index(t['word']) for t in trials])
    matrices={count:np.vstack([t['features'][count] for t in trials]) for count in POINT_COUNTS}
    distances={}
    for count in POINT_COUNTS:
        d=np.zeros((len(trials),len(trials)))
        for i in range(len(trials)):
            for j in range(i):d[i,j]=d[j,i]=dtw(trials[i]['series'][count],trials[j]['series'][count])
        distances[count]=d
    cache={}
    def predict(train,test,count,model):
        key=(tuple(train),tuple(test),count,model)
        if key not in cache:
            if model=='dtw':
                p=y[train[np.argmin(distances[count][np.ix_(test,train)],axis=1)]]
            else:
                scaler=StandardScaler().fit(matrices[count][train])
                x=scaler.transform(matrices[count][train]);xt=scaler.transform(matrices[count][test])
                if model=='1nn':p=y[train[np.argmin(((xt[:,None,:]-x[None,:,:])**2).sum(2),axis=1)]]
                elif model=='centroid':
                    centers=np.vstack([x[y[train]==label].mean(0) for label in range(8)])
                    p=np.argmin(((xt[:,None,:]-centers[None,:,:])**2).sum(2),axis=1)
                else:
                    alpha=float(model.split('_')[1])
                    operator=np.linalg.solve(x@x.T+alpha*np.eye(len(train)),(xt@x.T).T).T
                    p=(operator@np.eye(8)[y[train]]).argmax(1)
            cache[key]=p
        return cache[key]
    fixed=[];inner_rows=[];selections=[];nested=[]
    def append_rows(destination,test,p,**extra):
        for i,guess in zip(test,p):
            destination.append(dict(**extra,round=int(groups[i]),position=trials[i]['position'],
                actual=WORDS[y[i]],predicted=WORDS[int(guess)],correct=bool(guess==y[i])))
    for held in (1,2,3):
        train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
        scores={}
        for count in POINT_COUNTS:
            for model in MODELS:
                correct=0
                for inner in sorted(set(groups[train])):
                    it=train[groups[train]!=inner];iv=train[groups[train]==inner]
                    correct+=int((predict(it,iv,count,model)==y[iv]).sum())
                scores[count,model]=correct
                inner_rows.append(dict(test_round=held,n_points=count,model=model,inner_correct=correct,inner_n=len(train)))
                append_rows(fixed,test,predict(train,test,count,model),n_points=count,model=model)
            best=max(MODELS,key=lambda m:scores[count,m])
            append_rows(fixed,test,predict(train,test,count,best),n_points=count,model='training_selected_classifier')
            selections.append(dict(procedure='fixed_count_classifier_selection',test_round=held,
                n_points=count,model=best,inner_correct=scores[count,best],inner_n=len(train)))
        # Ascending point order breaks ties in favor of fewer points.
        for label,allowed in [('training_selected_points_fixed_ridge',[(n,'ridge_10') for n in POINT_COUNTS]),
                              ('training_selected_points_and_classifier',[(n,m) for n in POINT_COUNTS for m in MODELS])]:
            count,model=max(allowed,key=lambda c:scores[c])
            append_rows(nested,test,predict(train,test,count,model),procedure=label,n_points=count,model=model)
            selections.append(dict(procedure=label,test_round=held,n_points=count,model=model,
                inner_correct=scores[count,model],inner_n=len(train)))
        print(f'Completed held-out round {held}',flush=True)
    fixed=pd.DataFrame(fixed);nested=pd.DataFrame(nested);selections=pd.DataFrame(selections)
    table=[]
    for count in POINT_COUNTS:
        row=dict(points_per_channel=count,total_features=2*count+4)
        for name,model in [('fixed_ridge','ridge_10'),('selected_classifier','training_selected_classifier')]:
            a=fixed[(fixed.n_points==count)&(fixed.model==model)]
            row[name+'_correct']=int(a.correct.sum());row[name+'_accuracy_percent']=100*a.correct.mean()
            for g in (1,2,3):row[name+f'_round{g}_correct']=int(a[a['round']==g].correct.sum())
        table.append(row)
    table=pd.DataFrame(table)
    comparisons=[]
    for procedure,comparator in [('training_selected_points_fixed_ridge','ridge_10'),
                                  ('training_selected_points_and_classifier','training_selected_classifier')]:
        a=nested[nested.procedure==procedure]
        b=fixed[(fixed.n_points==32)&(fixed.model==comparator)]
        paired=a.merge(b,on=['round','position','actual'],suffixes=('_new','_32'))
        delta=(paired.correct_new.astype(int)-paired.correct_32.astype(int))
        by_round=delta.groupby(paired['round']).sum().to_numpy()
        # Exact, coarse paired sign-flip check at round level (only 2^3 outcomes).
        null=np.array([abs(np.dot(signs,by_round)) for signs in product((-1,1),repeat=len(by_round))])
        comparisons.append(dict(procedure=procedure,correct=int(a.correct.sum()),n=len(a),
            accuracy_percent=100*a.correct.mean(),baseline_32_correct=int(b.correct.sum()),
            gain_correct=int(delta.sum()),gain_percentage_points=100*delta.mean(),
            corrected_errors=int(((paired.correct_new)&(~paired.correct_32)).sum()),
            new_errors=int(((~paired.correct_new)&(paired.correct_32)).sum()),
            round_differences=by_round.tolist(),round_level_signflip_p=float((null>=abs(delta.sum())).mean())))
    for name,frame in [('point_count_comparison',table),('fixed_candidate_predictions',fixed),
                       ('nested_predictions',nested),('training_selections',selections),
                       ('inner_validation_scores',pd.DataFrame(inner_rows)),('nested_comparison',pd.DataFrame(comparisons))]:
        frame.to_csv(out/(name+'.csv'),index=False)
    # Verify controlled replication of the previously reported original procedure.
    old_path=Path(session)/'analysis_ml'/'word_trial_predictions.csv'
    if old_path.exists():
        old=pd.read_csv(old_path);old=old[old.inputs=='Respiratory belt']
        current=fixed[(fixed.n_points==32)&(fixed.model=='training_selected_classifier')]
        join=current.merge(old,on=['round','position','actual'],suffixes=('_new','_old'))
        assert len(join)==24 and (join.predicted_new==join.predicted_old).all(), '32-point replication mismatch'
    return table,pd.DataFrame(comparisons),selections


def make_figures(trials,table,out):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,ax=plt.subplots(figsize=(11,5))
    for prefix,label in [('fixed_ridge','Fixed Ridge, alpha=10'),
                         ('selected_classifier','Original training-only classifier selection')]:
        ax.plot(table.points_per_channel,table[prefix+'_accuracy_percent'],'-o',label=label)
    ax.axvline(32,color='gray',ls=':',label='Original 32 points')
    ax.axhline(12.5,color='gray',ls='--',label='Chance: 12.5%')
    ax.set_xticks(POINT_COUNTS);ax.set_ylim(0,100);ax.set_xlabel('Shape points per signal channel')
    ax.set_ylabel('Whole-round held-out word accuracy (%)')
    ax.set_title('Belt point-count comparison; fixed-count ranking is exploratory')
    ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'point_count_accuracy.png',dpi=150);plt.close(fig)
    trial=trials[0]
    fig,axes=plt.subplots(4,2,figsize=(13,11),sharex=True,sharey=True)
    shape=(trial['values']-trial['values'].mean(0))/(trial['values'].std(0)+1e-8)
    for ax,count in zip(axes.flat,POINT_COUNTS):
        ax.plot(trial['phase'],shape[:,0],color='gray',alpha=.5,label='Normalized belt waveform')
        ax.plot(np.linspace(0,1,count),trial['series'][count][:,0]*np.sqrt(2),'o-',ms=3,label='Classifier points')
        ax.set_title(f'{count} points per channel');ax.grid(alpha=.2)
    axes.flat[-1].axis('off');axes.flat[0].legend(fontsize=8)
    fig.supxlabel('Fraction of observed word window');fig.supylabel('Normalized belt amplitude')
    fig.suptitle(f"Sampling example: Round {trial['round']}, {trial['word']}")
    fig.tight_layout();fig.savefig(out/'point_count_sampling_example.png',dpi=150);plt.close(fig)


def run_analysis(session=SESSION,output=None):
    session=Path(session)
    out=Path(output) if output else ROOT/'analysis_p001'/'point_count_results'
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        trials,fs=load_trials(session)
        table,comparisons,selections=evaluate(trials,out,session)
        make_figures(trials,table,out)
    result=dict(subject=session.parent.name,session=session.name,points=list(POINT_COUNTS),
        n_trials=len(trials),sampling_rate_hz=fs,features_per_count='2 * points + 4 amplitude statistics',
        controlled_variables='Same two belt channels, causal filtering, 20 Hz bin averaging, within-word shape normalization, four amplitude summaries, and known windows. DTW warp window scaled to maintain 6/32 time fraction.',
        validation='Whole rounds held out. Point count and classifier selection use only inner training rounds. Ties prefer fewer points, then original classifier order. 32-point original procedure predictions reproduced exactly.',
        results=table.to_dict('records'),nested_comparisons=comparisons.to_dict('records'),
        caveats='One previously examined participant/session, 24 known word windows, original templates. Best fixed-count test score is post-hoc. Round-level paired sign-flip has only 8 outcomes and cannot establish small p-values or new-session generalization.',
        emg_used=False,spirometer_used=False)
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'point_count_report.md').write_text('\n'.join(['# P001 belt point-count experiment','',
        result['validation'],'',result['caveats'],'',table.to_string(index=False),'',
        '## Training-only point-count selection','',comparisons.to_string(index=False)]),encoding='utf-8')
    print(table[['points_per_channel','fixed_ridge_correct','selected_classifier_correct']].to_string(index=False),flush=True)
    print(comparisons.to_string(index=False),flush=True)
    print('Completed:',out,flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,default=SESSION)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();run_analysis(args.session,args.output)
