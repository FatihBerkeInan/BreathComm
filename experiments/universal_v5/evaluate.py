"""Nested leave-subject-out selection, plus pooled held-round comparison."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from processing import read_recording
from universal import PatternModel,features,PATTERNS,MODES,CANDIDATES
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run():
    begin=time.monotonic();cohort=json.loads((ROOT/'analysis_cohort.json').read_text());subjects=cohort['included_subjects'];rows=[];hashes=[]
    for subject in subjects:
        folder=next((ROOT/'word_rounds_data_new/word_rounds_data'/subject).glob('session_*'))
        recording=read_recording(folder);meta=json.loads((folder/'session.json').read_text())
        for r in recording['rows']:
            r.update(subject=subject,mapping=meta['mapping'],pattern=meta['mapping'][r['word']]);rows.append(r)
        hashes.append(dict(subject=subject,sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()))
    (HERE/'cohort.json').write_text(json.dumps(cohort,indent=2))
    (HERE/'results/input_hashes.json').write_text(json.dumps(hashes,indent=2))
    npattern=np.array([r['pattern'] for r in rows]);word=np.array([r['word'] for r in rows]);person=np.array([r['subject'] for r in rows]);rounds=np.array([r['round'] for r in rows]);ids=np.arange(len(rows))
    X={(mode,rep):np.array([features(r['signal'],mode,rep) for r in rows]) for mode in MODES for rep in ['wave','events','both']}
    cache={};predictions=[];selection=[];candidate_results=[]

    def fit_predict(train,test,mode,candidate):
        rep,kind=candidate;key=(tuple(train),mode,rep,kind)
        if key not in cache:cache[key]=PatternModel(mode,rep,kind).fit(X[mode,rep][train],npattern[train])
        scores=cache[key].scores(X[mode,rep][test]);guesses=[]
        for i,score in zip(test,scores):
            available=set(rows[i]['mapping'].values());valid=[PATTERNS.index(p) for p in available]
            guesses.append(PATTERNS[max(valid,key=lambda j:score[j])])
        return np.array(guesses),scores.argmax(1)

    folds=[('unseen_subject',s,ids[person!=s],ids[person==s]) for s in subjects]+[('pooled_held_round',str(r),ids[rounds!=r],ids[rounds==r]) for r in [1,2,3]]
    for protocol,held,train,test in folds:
        assert not set(train)&set(test)
        if protocol=='unseen_subject':assert not set(person[train])&set(person[test])
        for mode in MODES:
            inner=[]
            for candidate in CANDIDATES:
                flags=[]
                for validation_person in sorted(set(person[train])):
                    a=train[person[train]!=validation_person];b=train[person[train]==validation_person]
                    guess,_=fit_predict(a,b,mode,candidate);flags.extend(guess==npattern[b])
                inner.append(float(np.mean(flags)))
            best=int(np.argmax(inner));chosen=CANDIDATES[best]
            selection.append(dict(protocol=protocol,held_out=held,mode=mode,representation=chosen[0],kind=chosen[1],inner_accuracy=inner[best],training_subjects=sorted(set(person[train])),train_n=len(train),test_n=len(test)))
            for ci,candidate in enumerate(CANDIDATES):
                guess,unrestricted=fit_predict(train,test,mode,candidate)
                candidate_results.append(dict(protocol=protocol,held_out=held,mode=mode,representation=candidate[0],kind=candidate[1],correct=int(np.sum(guess==npattern[test])),n=len(test)))
                if ci==best:
                    for i,g,ug in zip(test,guess,unrestricted):
                        inverse={v:k for k,v in rows[i]['mapping'].items()}
                        predictions.append(dict(protocol=protocol,held_out=held,mode=mode,subject=person[i],round=int(rounds[i]),position=rows[i]['position'],actual=word[i],actual_pattern=npattern[i],predicted=inverse[g],predicted_pattern=g,correct=g==npattern[i],unrestricted_pattern_correct=PATTERNS[ug]==npattern[i],representation=candidate[0],kind=candidate[1]))
            # Fixed direct-word baseline: demonstrates contradictory per-person mappings.
            clf=make_pipeline(StandardScaler(),SVC(C=1,gamma='scale',class_weight='balanced'));clf.fit(X[mode,'wave'][train],word[train]);guess=clf.predict(X[mode,'wave'][test])
            for i,g in zip(test,guess):predictions.append(dict(protocol=protocol,held_out=held,mode=mode+'_direct_word_baseline',subject=person[i],round=int(rounds[i]),position=rows[i]['position'],actual=word[i],predicted=g,correct=g==word[i]))
        pd.DataFrame(predictions).to_csv(HERE/'results/predictions.csv',index=False)
        (HERE/'results/selection.json').write_text(json.dumps(selection,indent=2))
        print(protocol,held,'complete',round(time.monotonic()-begin,1),'seconds',flush=True)
        cache.clear()
    frame=pd.DataFrame(predictions)
    for grouping,name in [(['protocol','mode'],'accuracy.csv'),(['protocol','mode','subject'],'accuracy_by_subject.csv')]:
        result=frame.groupby(grouping).correct.agg(['sum','size']);result['accuracy_percent']=100*result['sum']/result['size'];result.to_csv(HERE/'results'/name)
    candidates=pd.DataFrame(candidate_results);candidates.to_csv(HERE/'results/candidates.csv',index=False)
    # Final shared models chosen using LOSO validation on all included people.
    configurations=[]
    for mode in MODES:
        scores=candidates[(candidates.protocol=='unseen_subject')&(candidates['mode']==mode)].groupby(['representation','kind'])[['correct','n']].sum();scores['accuracy']=scores.correct/scores.n
        chosen=max(CANDIDATES,key=lambda c:scores.loc[c,'accuracy']);rep,kind=chosen
        model=PatternModel(mode,rep,kind).fit(X[mode,rep],npattern)
        joblib.dump(model,HERE/'models'/f'universal_{mode}.joblib')
        configurations.append(dict(mode=mode,representation=rep,kind=kind,training_trials=len(rows),training_subjects=subjects,selection_loso_accuracy=float(scores.loc[chosen,'accuracy'])))
    (HERE/'models/configurations.json').write_text(json.dumps(configurations,indent=2))
    print(frame.groupby(['protocol','mode']).correct.agg(['sum','size','mean']).to_string(),flush=True)
    print('Completed',round(time.monotonic()-begin,1),'seconds',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
