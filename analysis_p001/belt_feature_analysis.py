"""Belt-only respiratory morphology and nested recursive feature elimination.

Input predictors: timestamp and respiration belt only. Experiment ranges provide
known word boundaries and labels, never template values or spirometer features.
EMG code/data are neither imported nor modified. No network or editor integration.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSION = ROOT/'word_rounds_data/P001/session_20261020_231037_227334'
WORDS = ['YES','NO','HELP','WATER','STOP','PAIN','MORE','BATHROOM']
MODEL_HZ = 20.


def causal_filter(x, fs, cutoff, kind, order=3):
    sos = signal.butter(order, cutoff, btype=kind, fs=fs, output='sos')
    return signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos)*x[0])[0]


def process_belt(t, raw, fs):
    """Causal filters reset per recording segment; average into 20 Hz bins."""
    low = causal_filter(raw, fs, 3., 'lowpass')
    hp = causal_filter(low, fs, .03, 'highpass', 2)
    step = max(1, int(round(fs/MODEL_HZ)))
    n = len(t)//step
    return (t[step-1:n*step:step], raw[:n*step].reshape(n,step).mean(1),
            hp[:n*step].reshape(n,step).mean(1))


def _finite(value):
    return float(value) if np.isfinite(value) else 0.


def extract_features(t, belt, calibration_scale):
    """One observed window -> named features and detected belt activity events.

    Belt activity is not airflow. The onset/offset uses 20% excursion crossings;
    rise/fall durations and inactivity are signal proxies, not validated Ti/Te.
    Up to three most prominent peaks are described in chronological order. Missing
    events use zero plus explicit detected flags; events are never forced to exist.
    """
    t, belt = np.asarray(t,float), np.asarray(belt,float)
    if len(t)<12 or np.any(~np.isfinite(belt)) or np.any(np.diff(t)<=0):
        raise ValueError('Feature extraction needs finite belt samples on an increasing clock.')
    t = t-t[0]
    dt = float(np.median(np.diff(t)))
    scale = max(float(calibration_scale), 1e-8)
    y = belt/scale
    smooth = signal.savgol_filter(y, min(9,len(y)//2*2-1), 2)
    residual = y-smooth
    noise = 1.4826*np.median(np.abs(residual-np.median(residual)))
    y = smooth
    d = np.gradient(y,t)
    dd = np.gradient(d,t)
    span = float(np.ptp(y))
    peaks, properties = signal.find_peaks(y, distance=max(1,round(.65/dt)),
                                           prominence=max(.12*span,4*noise,1e-6))
    prominent = np.sort(peaks[np.argsort(properties['prominences'])[-3:]])
    events=[]
    for j,p in enumerate(prominent):
        lower = int(prominent[j-1]) if j else 0
        upper = int(prominent[j+1]) if j+1<len(prominent) else len(y)-1
        left = lower+int(np.argmin(y[lower:p+1]))
        right = int(p)+int(np.argmin(y[p:upper+1]))
        if left==p or right==p:
            continue
        rise = y[p]-y[left]
        fall = y[p]-y[right]
        on = left+int(np.flatnonzero(y[left:p+1]>=y[left]+.2*rise)[0])
        off = int(p)+int(np.flatnonzero(y[p:right+1]<=y[right]+.2*fall)[0])
        on50 = left+int(np.flatnonzero(y[left:p+1]>=y[left]+.5*rise)[0])
        off50 = int(p)+int(np.flatnonzero(y[p:right+1]<=y[right]+.5*fall)[0])
        baseline = np.interp(t[left:right+1],[t[left],t[right]],[y[left],y[right]])
        activity = np.maximum(y[left:right+1]-baseline,0)
        duration=t[off]-t[on]
        rp=max(1,round((p-on+1)/4));fp=max(1,round((off-p+1)/4))
        area=float(np.trapz(activity,t[left:right+1]))
        ev=dict(onset_index=on,peak_index=int(p),offset_index=off,
            left_index=left,right_index=right,
            onset_s=t[on],peak_s=t[p],offset_s=t[off],
            complete=float(left>0 and right<len(y)-1),
            amplitude_cal=rise,prominence_cal=min(rise,fall),
            excursion_cal=max(rise,fall),duration_s=duration,
            rise_time_s=t[p]-t[on],fall_time_s=t[off]-t[p],
            width50_s=t[off50]-t[on50],
            rise_fraction=(t[p]-t[on])/max(duration,dt),
            area_cal_s=area,
            rise_area_cal_s=float(np.trapz(activity[:p-left+1],t[left:p+1])),
            fall_area_cal_s=float(np.trapz(activity[p-left:],t[p:right+1])),
            area_shape_factor=area/max(max(rise,fall)*(t[right]-t[left]),1e-8),
            max_rise_cal_per_s=float(d[on:p+1].max()),
            max_fall_cal_per_s=float(-d[p:off+1].min()),
            initial_rise_cal_per_s=float(d[on:min(p+1,on+rp)].mean()),
            final_rise_cal_per_s=float(d[max(on,p-rp+1):p+1].mean()),
            initial_fall_cal_per_s=float(d[p:min(off+1,p+fp)].mean()),
            final_fall_cal_per_s=float(d[max(p,off-fp+1):off+1].mean()),
            signal_sd_cal=float(y[on:off+1].std()),
            slope_sd_cal_per_s=float(d[on:off+1].std()),
            peak_curvature_cal_per_s2=float(dd[p]))
        events.append({k:_finite(v) for k,v in ev.items()})
    features={}
    def put(name,value): features[name]=_finite(value)
    put('detected_peak_count',len(peaks))
    put('described_breath_count',len(events))
    put('complete_breath_count',sum(e['complete'] for e in events))
    put('window_range_cal',span)
    put('window_sd_cal',y.std())
    put('window_iqr_cal',stats.iqr(y))
    put('window_mad_cal',np.median(np.abs(y-np.median(y))))
    put('window_rms_cal',np.sqrt(np.mean((y-y.mean())**2)))
    put('window_skew',stats.skew(y) if span>1e-8 else 0)
    put('window_kurtosis',stats.kurtosis(y) if span>1e-8 else 0)
    for percentile in (5,25,50,75,95):
        put(f'window_p{percentile}_cal',np.percentile(y,percentile)-np.median(y))
    for name,value in [('mean',d.mean()),('sd',d.std()),('rms',np.sqrt(np.mean(d*d))),
                       ('p5',np.percentile(d,5)),('p95',np.percentile(d,95)),
                       ('maximum',d.max()),('minimum',d.min())]:
        put(f'window_slope_{name}_cal_per_s',value)
    put('total_variation_cal',np.abs(np.diff(y)).sum())
    put('curvature_rms_cal_per_s2',np.sqrt(np.mean(dd*dd)))
    edge=max(2,round(.5/dt))
    put('initial_rate_cal_per_s',d[:edge].mean())
    put('final_rate_cal_per_s',d[-edge:].mean())
    inactive=np.abs(d)<max(.08,.1*np.percentile(np.abs(d),95))
    put('low_motion_fraction',inactive.mean())
    lengths=np.diff(np.r_[0,np.flatnonzero(np.diff(inactive.astype(int)))+1,len(y)])
    states=inactive[np.r_[0,np.flatnonzero(np.diff(inactive.astype(int)))+1]]
    put('longest_low_motion_s',max(lengths[states],default=0)*dt)
    f,power=signal.periodogram(y-y.mean(),fs=1/dt)
    total=power.sum()+1e-12
    for a,b in ((.08,.25),(.25,.5),(.5,1),(1,2),(2,5)):
        put(f'relative_power_{a:g}_{b:g}_hz',power[(f>=a)&(f<b)].sum()/total)
    eligible=(f>=.08)&(f<=3)
    put('dominant_frequency_hz',f[eligible][np.argmax(power[eligible])])
    put('spectral_centroid_hz',np.sum(f*power)/total)
    prob=power/total
    put('spectral_entropy',-np.sum(prob*np.log(prob+1e-12)))
    for lag in (.25,.5,1.,2.,3.,4.):
        k=round(lag/dt)
        put(f'autocorrelation_{lag:g}_s',np.corrcoef(y[:-k],y[k:])[0,1]
            if k<len(y)-3 and y[:-k].std()>1e-8 and y[k:].std()>1e-8 else 0)
    event_keys=['complete','onset_s','peak_s','offset_s','amplitude_cal','prominence_cal',
        'excursion_cal','duration_s','rise_time_s','fall_time_s','width50_s','rise_fraction',
        'area_cal_s','rise_area_cal_s','fall_area_cal_s','area_shape_factor',
        'max_rise_cal_per_s','max_fall_cal_per_s','initial_rise_cal_per_s',
        'final_rise_cal_per_s','initial_fall_cal_per_s','final_fall_cal_per_s',
        'signal_sd_cal','slope_sd_cal_per_s','peak_curvature_cal_per_s2']
    for j in range(3):
        put(f'breath{j+1}_detected',j<len(events))
        for key in event_keys:
            put(f'breath{j+1}_{key}',events[j][key] if j<len(events) else 0)
        for key in ('amplitude_cal','area_cal_s','duration_s','rise_time_s','fall_time_s'):
            values=np.array([e[key] for e in events])
            put(f'breath{j+1}_{key}_relative_to_max',
                events[j][key]/max(values.max(),1e-6) if j<len(events) else 0)
        put(f'breath{j+1}_amplitude_rank',
            1+sum(e['amplitude_cal']<events[j]['amplitude_cal'] for e in events) if j<len(events) else 0)
    for j in range(2):
        present=j+1<len(events)
        a,b=(events[j],events[j+1]) if present else ({},{})
        for key,value in [('inactive_gap_s',b.get('onset_s',0)-a.get('offset_s',0)),
                          ('onset_interval_s',b.get('onset_s',0)-a.get('onset_s',0)),
                          ('peak_interval_s',b.get('peak_s',0)-a.get('peak_s',0))]:
            put(f'pair{j+1}_{key}',value if present else 0)
        for key in ('amplitude_cal','duration_s','area_cal_s','rise_time_s','fall_time_s'):
            put(f'pair{j+1}_{key}_ratio',b.get(key,0)/max(abs(a.get(key,0)),1e-6) if present else 0)
            put(f'pair{j+1}_{key}_difference',b.get(key,0)-a.get(key,0) if present else 0)
    for key in ('amplitude_cal','duration_s','rise_time_s','fall_time_s','area_cal_s',
                'max_rise_cal_per_s','max_fall_cal_per_s','width50_s'):
        values=np.array([e[key] for e in events])
        for statistic,value in [('mean',values.mean() if len(values) else 0),
                                ('sd',values.std() if len(values) else 0),
                                ('cv',values.std()/max(abs(values.mean()),1e-6) if len(values) else 0)]:
            put(f'across_breaths_{key}_{statistic}',value)
    return features,events,y


def load_features(session):
    session=Path(session)
    meta=json.loads((session/'session.json').read_text())
    # Deliberately do not load EMG, spirometry, stimulus target, or ADC auxiliary columns.
    df=pd.read_csv(session/'samples.csv',usecols=['source_time_s','resp_belt'])
    t=df.source_time_s.to_numpy();fs=(len(t)-1)/(t[-1]-t[0])
    calibration=next(r for r in meta['ranges'] if r['phase']=='calibration')
    c=df[(df.source_time_s>=calibration['start_source_s']) & (df.source_time_s<calibration['end_source_s'])]
    ct,cr,cy=process_belt(c.source_time_s.to_numpy(),c.resp_belt.to_numpy(),fs)
    # Discard the filter warm-up in the independent, unlabeled calibration segment.
    stable=cy[ct>=ct[0]+4]
    calibration_scale=max(float(np.percentile(stable,95)-np.percentile(stable,5)),1e-8)
    rows=[];audit=[];examples=[]
    for group in sorted({r['round'] for r in meta['ranges'] if r['phase']=='word'}):
        ranges=[r for r in meta['ranges'] if r.get('round')==group]
        left=min(r['start_source_s'] for r in ranges);right=max(r['end_source_s'] for r in ranges)
        a=df[(df.source_time_s>=left)&(df.source_time_s<right)]
        bt,raw,processed=process_belt(a.source_time_s.to_numpy(),a.resp_belt.to_numpy(),fs)
        # Comparator reproduces the original belt-only 32-point representation.
        low=causal_filter(a.resp_belt.to_numpy(),fs,5,'lowpass')
        hp=causal_filter(low,fs,.03,'highpass',2)
        derivative=signal.lfilter(np.ones(max(1,round(fs*.05)))/max(1,round(fs*.05)),[1.],
                                 np.r_[0,np.diff(low)]*fs)
        step=round(fs/MODEL_HZ);n=len(bt)
        old_belt=np.column_stack([hp,derivative])[:n*step].reshape(n,step,2).mean(1)
        for r in ranges:
            if r['phase']!='word': continue
            mask=(bt>=r['start_source_s'])&(bt<r['end_source_s'])
            tt=bt[mask]-r['start_source_s']
            features,events,y=extract_features(tt,processed[mask],calibration_scale)
            values=old_belt[mask]
            z=(values-values.mean(0))/(values.std(0)+1e-8)
            phase=tt/(r['end_source_s']-r['start_source_s'])
            sampled=np.column_stack([np.interp(np.linspace(0,1,32),phase,z[:,j]) for j in range(2)])
            comparator=np.r_[sampled.ravel(),values.std(0),np.percentile(values,95,axis=0)-np.percentile(values,5,axis=0)]
            row={'round':group,'position':r['position'],'word':r['word'],**features}
            rows.append(row)
            examples.append(dict(round=group,position=r['position'],word=r['word'],t=tt,
                raw=raw[mask],processed=processed[mask],normalized=y,events=events,waveform=comparator))
            for i,event in enumerate(events,1): audit.append(dict(round=group,position=r['position'],word=r['word'],breath=i,**event))
    frame=pd.DataFrame(rows)
    return frame,pd.DataFrame(audit),examples,dict(sampling_rate_hz=fs,model_rate_hz=MODEL_HZ,
        calibration_belt_scale_adc=calibration_scale,signal_columns=['source_time_s','resp_belt'])


def ridge_model():
    return make_pipeline(StandardScaler(),RidgeClassifier(alpha=10.,solver='lsqr'))


def tree_model():
    return make_pipeline(StandardScaler(),ExtraTreesClassifier(n_estimators=100,
        max_features=.7,min_samples_leaf=1,random_state=31,n_jobs=1))


def selector():
    return RFECV(tree_model(),step=5,min_features_to_select=5,
                 cv=LeaveOneGroupOut(),scoring='accuracy',n_jobs=1,
                 importance_getter='named_steps.extratreesclassifier.feature_importances_')


def evaluate(frame,examples,out):
    names=[c for c in frame if c not in ('round','position','word')]
    X=frame[names].to_numpy();y=frame.word.to_numpy();groups=frame['round'].to_numpy()
    waveform=np.vstack([e['waveform'] for e in examples])
    assert np.isfinite(X).all()
    predictions=[];folds=[];selected=[];curves=[]
    methods=['Waveform features (68), Ridge','All respiratory features, Ridge',
             'RFECV respiratory features, Extra Trees','All respiratory features, Extra Trees']
    for train,test in LeaveOneGroupOut().split(X,y,groups):
        held=int(groups[test][0])
        fitted=selector().fit(X[train],y[train],groups=groups[train])
        counts=sorted(set(list(range(len(names),5,-5))+[5]))
        scores=fitted.cv_results_['mean_test_score']
        assert len(counts)==len(scores)
        for k,mean,sd in zip(counts,scores,fitted.cv_results_['std_test_score']):
            curves.append(dict(test_round=held,n_features=k,inner_accuracy=mean,inner_sd=sd))
        for name,keep,rank in zip(names,fitted.support_,fitted.ranking_):
            selected.append(dict(test_round=held,feature=name,selected=bool(keep),rank=int(rank)))
        candidates=[ridge_model().fit(waveform[train],y[train]),
                    ridge_model().fit(X[train],y[train]),fitted,
                    tree_model().fit(X[train],y[train])]
        for name,model,xt in zip(methods,candidates,[waveform[test],X[test],X[test],X[test]]):
            p=model.predict(xt)
            folds.append(dict(method=name,test_round=held,correct=int((p==y[test]).sum()),
                n=len(test),n_features=68 if name==methods[0] else int(fitted.n_features_) if name==methods[2] else len(names)))
            for i,guess in zip(test,p):
                predictions.append(dict(method=name,round=int(groups[i]),position=int(frame.position.iloc[i]),
                    actual=y[i],predicted=guess,correct=bool(guess==y[i])))
        print(f'Finished held-out round {held}: RFECV retained {fitted.n_features_}/{len(names)} features',flush=True)
    pred=pd.DataFrame(predictions);folds=pd.DataFrame(folds);selection=pd.DataFrame(selected)
    metrics=[]
    for method in methods:
        p=pred[pred.method==method]
        metrics.append(dict(method=method,correct=int(p.correct.sum()),n=len(p),
            accuracy_percent=100*accuracy_score(p.actual,p.predicted),
            balanced_accuracy_percent=100*balanced_accuracy_score(p.actual,p.predicted)))
    metric=pd.DataFrame(metrics)
    stability=selection.groupby('feature').agg(selected_outer_folds=('selected','sum'),mean_rank=('rank','mean')).reset_index()
    stability['fraction_selected']=stability.selected_outer_folds/len(np.unique(groups))
    final=selector().fit(X,y,groups=groups)
    stability['selected_final_fit']=stability.feature.isin(np.array(names)[final.support_])
    stability=stability.sort_values(['selected_outer_folds','mean_rank'],ascending=[False,True])
    import joblib
    joblib.dump(dict(selector=final,feature_names=names,words=WORDS,
        interpretation='All-data fit for future testing; do not use its in-sample predictions as accuracy.'),out/'belt_rfecv_candidate.joblib')
    for name,value in [('model_metrics',metric),('heldout_word_predictions',pred),('results_by_round',folds),
                        ('feature_selection_by_round',selection),('feature_stability',stability),
                        ('feature_count_validation',pd.DataFrame(curves))]:
        value.to_csv(out/(name+'.csv'),index=False)
    return metric,folds,stability,pd.DataFrame(curves),pred,int(final.n_features_)


def make_figures(examples,metrics,folds,stability,curves,pred,out):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'font.size':10})
    example=examples[0]
    fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True)
    axes[0].plot(example['t'],example['raw']);axes[0].set_ylabel('Raw belt (ADC)')
    axes[1].plot(example['t'],example['processed']);axes[1].set_ylabel('Filtered belt (ADC)')
    axes[2].plot(example['t'],example['normalized'],label='Normalized, smoothed belt')
    for i,e in enumerate(example['events'],1):
        l,p,r=[int(e[k]) for k in ('onset_index','peak_index','offset_index')]
        tt=example['t'];yy=example['normalized']
        for ix,marker,label in [(l,'^','20% onset'),(p,'o','Peak'),(r,'v','20% offset')]:
            axes[2].scatter(tt[ix],yy[ix],marker=marker,s=45,label=label if i==1 else None)
        axes[2].axvspan(tt[l],tt[r],alpha=.08,color='tab:blue')
        axes[2].annotate(str(i),(tt[p],yy[p]),xytext=(4,8),textcoords='offset points')
    axes[2].set_ylabel('Belt / calibration excursion');axes[2].set_xlabel('Seconds within known word window')
    axes[2].legend(ncol=2,fontsize=9)
    fig.suptitle(f"Belt feature detection: Round {example['round']}, {example['word']}")
    fig.tight_layout();fig.savefig(out/'belt_feature_detection.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    curve=curves.groupby('n_features').inner_accuracy.agg(['mean','min','max'])
    ax.plot(curve.index,100*curve['mean'],marker='o',ms=3)
    ax.fill_between(curve.index,100*curve['min'],100*curve['max'],alpha=.15,label='Range across outer training sets')
    ax.set_xlabel('Features retained');ax.set_ylabel('Inner validation accuracy (%)');ax.set_ylim(0,100)
    ax.set_title('Feature elimination: training-round validation only');ax.legend()
    fig.tight_layout();fig.savefig(out/'feature_elimination_curve.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5))
    labels=['Waveform\nRidge','All respiratory\nRidge','RFECV respiratory\nExtra Trees','All respiratory\nExtra Trees']
    bars=ax.bar(labels,metrics.accuracy_percent)
    for bar,row in zip(bars,metrics.itertuples()):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f'{row.correct}/{row.n} ({row.accuracy_percent:.1f}%)',ha='center')
    ax.axhline(12.5,color='gray',ls='--',label='Chance: 12.5%');ax.set_ylim(0,105)
    ax.set_ylabel('Held-out word accuracy (%)');ax.set_title('Belt-only word prediction: entire rounds held out');ax.legend()
    fig.tight_layout();fig.savefig(out/'belt_model_comparison.png',dpi=150);plt.close(fig)
    top=stability.head(20).iloc[::-1]
    fig,ax=plt.subplots(figsize=(12,8));ax.barh(top.feature,top.selected_outer_folds)
    ax.set_xticks([0,1,2,3]);ax.set_xlabel('Outer training sets selecting this feature (out of 3)')
    ax.set_title('Feature selection stability; correlated features can substitute for one another')
    fig.tight_layout();fig.savefig(out/'feature_selection_stability.png',dpi=150);plt.close(fig)
    p=pred[pred.method=='RFECV respiratory features, Extra Trees']
    cm=confusion_matrix(p.actual,p.predicted,labels=WORDS)
    fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=3)
    for i in range(8):
        for j in range(8):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>=2 else 'black')
    ax.set_xticks(range(8),WORDS,rotation=45,ha='right');ax.set_yticks(range(8),WORDS)
    ax.set_xlabel('Predicted word');ax.set_ylabel('Actual word');ax.set_title('RFECV belt respiratory features: held-out predictions')
    fig.colorbar(im,ax=ax,label='Trials');fig.tight_layout();fig.savefig(out/'belt_rfecv_confusion.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(6,4,figsize=(16,17))
    for ax,ex in zip(axes.flat,examples):
        ax.plot(ex['t'],ex['normalized'],lw=1)
        for ev in ex['events']:
            ix=int(ev['peak_index']);ax.plot(ex['t'][ix],ex['normalized'][ix],'o',ms=3)
            ax.axvspan(ex['t'][int(ev['onset_index'])],ex['t'][int(ev['offset_index'])],alpha=.10)
        ax.set_title(f"R{ex['round']} {ex['word']} ({len(ex['events'])} detected)",fontsize=9)
    fig.supxlabel('Seconds within word window');fig.supylabel('Normalized belt')
    fig.suptitle('Detection audit: all 24 trials; no manual correction',y=1.002)
    fig.tight_layout();fig.savefig(out/'all_trial_detection_audit.png',dpi=130,bbox_inches='tight');plt.close(fig)


def run_pipeline(session=DEFAULT_SESSION,output=None):
    session=Path(session)
    out=Path(output) if output else ROOT/'analysis_p001'/'belt_feature_results'
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        frame,audit,examples,info=load_features(session)
        frame.to_csv(out/'belt_trial_features.csv',index=False)
        audit.to_csv(out/'detected_breath_events.csv',index=False)
        names=[c for c in frame if c not in ('round','position','word')]
        pd.DataFrame([dict(feature=n,description=n.replace('_',' '),
            group='breath morphology' if n.startswith('breath') else 'between-breath pattern' if n.startswith('pair') else 'global or variability',
            missing='Zero for missing events, with explicit detected flags') for n in names]).to_csv(out/'feature_dictionary.csv',index=False)
        metrics,folds,stability,curves,pred,nfinal=evaluate(frame,examples,out)
        make_figures(examples,metrics,folds,stability,curves,pred,out)
    result=dict(subject='P001',session=session.name,n_trials=len(frame),n_features=len(names),
        final_fit_feature_count=nfinal,signal_info=info,metrics=metrics.to_dict('records'),
        retained_features_by_outer_round=folds[folds.method=='RFECV respiratory features, Extra Trees'][['test_round','n_features']].to_dict('records'),
        final_features=stability[stability.selected_final_fit].feature.tolist(),
        validation='Outer leave-one-round-out; RFECV uses inner leave-one-training-round-out. Scaling and elimination are refitted within every inner split. Final all-data fit has no new test score.',
        limitations='Exploratory: only 24 known word windows from one previously inspected session, original templates. Detector noise threshold and relative features revised after a first-pass signal audit; classifier changed from linear Ridge to nonlinear Extra Trees. The initial run is retained separately. Event timings are belt activity proxies, not validated airflow inspiration or hold measures. No new permutation significance or independent-session accuracy claimed.',
        source_columns=['source_time_s','resp_belt'],emg_used=False,spirometer_used=False)
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# P001 belt respiratory features and RFECV','',result['validation'],'',result['limitations'],'',
        f"Extracted {len(names)} features. RFECV retained {nfinal} in the final all-data candidate fit.",'',metrics.to_string(index=False),'',
        '## Final candidate features (not independently validated)','',*['- '+n for n in result['final_features']],'',
        '## Reproduce','', 'python analysis_p001/belt_feature_analysis.py','',
        'EMG and spirometer measurements are not loaded by this analysis. Source recordings are unchanged.']
    (out/'belt_feature_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(metrics.to_string(index=False),flush=True)
    print(f'Completed: {out}',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,default=DEFAULT_SESSION)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run_pipeline(args.session,args.output)
