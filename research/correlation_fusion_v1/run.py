"""A frozen, derived-feature-only fusion experiment. Does not read raw recordings."""
from pathlib import Path
import argparse, sys, os, json, hashlib, time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def guard(event,args):
    if event in {'subprocess.Popen','os.system','os.startfile'}:
        raise PermissionError('This local experiment prohibits child processes: '+event)
    if event.startswith('socket.') or event in {'urllib.Request','http.client.connect','http.client.send'}:
        raise RuntimeError('This local experiment prohibits network access: '+event)
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        path=os.fsdecode(args[0]).replace('\\','/').lower()
        if path.endswith('/samples.csv'):raise RuntimeError('Raw samples.csv access is prohibited in this experiment')
sys.addaudithook(guard)
import platform
if sys.platform=='win32':
    v=sys.getwindowsversion();info=platform.uname_result('Windows','',str(v.major),f'{v.major}.{v.minor}.{v.build}',os.environ.get('PROCESSOR_ARCHITECTURE','AMD64'))
    info.__dict__['processor']=os.environ.get('PROCESSOR_IDENTIFIER','');platform._uname_cache=info
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0, str(HERE.parent))
import numpy as np,pandas as pd,joblib
from scipy import ndimage
from threadpoolctl import threadpool_limits
from system import WORDS
WEIGHTS=[0.,.1,.25,.5,.75,1.]


def curve(template,t):
    out=np.zeros(len(t))
    for b in template['breaths']:
        active=(t>=b['start'])&(t<b['start']+b['inspiration_s'])
        out[active]=b['amplitude']*np.sin(np.pi*(t[active]-b['start'])/b['inspiration_s'])**2
    return out
def direct_options(signals,book):
    result={}
    for kind in ['level','derivative','positive_derivative']:
        for lag in [0.,-.5,.25,.5,1.]:
            scores=[]
            for s in signals:
                t=s['time'];y=s['belt_rawlow'].copy()
                if kind!='level':
                    y=ndimage.gaussian_filter1d(y,.08/np.median(np.diff(t)),mode='nearest');y=np.gradient(y,t)
                    if kind=='positive_derivative':y=np.maximum(y,0)
                a=y-y.mean();b=np.array([curve(book[w],t-lag) for w in WORDS]);b-=b.mean(1,keepdims=True)
                scores.append(b@a/(np.linalg.norm(b,axis=1)*np.linalg.norm(a)+1e-12))
            result[f'{kind}_lag{lag}']=np.asarray(scores)
    return result
def choose_policy(options,labels,indices):
    return max(options,key=lambda k:int(np.sum(options[k][indices].argmax(1)==labels[indices])))
def norm(scores):return (scores-scores.mean(1,keepdims=True))/(scores.std(1,keepdims=True)+1e-8)
def unit(x):
    x=x-x.mean(axis=-1,keepdims=True);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def emg_scores(waves,labels,train,test):
    assert set(labels[train])==set(range(8))
    refs=unit(np.array([waves[train][labels[train]==i].mean(0) for i in range(8)]))
    return unit(waves[test])@refs.T,refs
def select_weight(options,waves,labels,groups,train):
    inner_scores=[];truth=[];audit=[]
    for held in sorted(set(groups[train])):
        tr=train[groups[train]!=held];va=train[groups[train]==held]
        assert not set(tr)&set(va)
        policy=choose_policy(options,labels,tr)
        e,_=emg_scores(waves,labels,tr,va)
        inner_scores.append((norm(options[policy][va]),norm(e)));truth.append(labels[va])
        audit.append({'training_rounds':sorted(set(groups[tr].tolist())),'validation_round':int(held),'belt_policy':policy})
    truth=np.concatenate(truth)
    counts=[int(np.sum(np.concatenate([(1-w)*b+w*e for b,e in inner_scores]).argmax(1)==truth)) for w in WEIGHTS]
    return WEIGHTS[int(np.argmax(counts))],counts,audit
def feature_hash(s):
    h=hashlib.sha256()
    for name in ['time','belt_rawlow','emg_sequence']:
        a=np.ascontiguousarray(s[name]);h.update(name.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def recover(subject, frozen, models, expected_hashes):
    base=frozen[(frozen.subject==subject)&(frozen.procedure=='direct_template_training_selected')].sort_values(['round','position'])
    assert len(base)==24 and not base.duplicated(['round','position']).any()
    mapping={};hashes={};source_hashes={};book=None
    for held in [1,2,3]:
        relative = f'pretrained/{subject}/word_round{held}.joblib'
        path = models / subject / f'word_round{held}.joblib'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_hashes[relative]:
            raise ValueError(f'Model checksum mismatch: {relative}')
        source_hashes[relative] = digest
        bundle=joblib.load(path);assert bundle['test_round']==held and held not in bundle['training_rounds']
        assert sorted(bundle['training_rounds'])==[x for x in [1,2,3] if x!=held]
        model=bundle['system'].model
        rows=base[base['round'].isin(bundle['training_rounds'])]
        assert len(rows)==len(model.signals)==len(model.labels)==16
        for (_,r),s,label in zip(rows.iterrows(),model.signals,model.labels):
            key=(int(r['round']),int(r.position));assert WORDS[int(label)]==r.actual
            h=feature_hash(s)
            if key in hashes:assert hashes[key]==h,'Cached features disagree across frozen training folds'
            mapping[key]=s;hashes[key]=h
        if book is not None:assert book==bundle['codebook']
        book=bundle['codebook']
    assert len(mapping)==24
    signals=[mapping[(int(r['round']),int(r.position))] for _,r in base.iterrows()]
    return base.reset_index(drop=True),signals,book,source_hashes

def run(release_root, OUT):
    started = time.monotonic()
    models = release_root / 'pretrained'
    manifest = json.loads((release_root / 'dataset/manifest.json').read_text())
    cohort = manifest['reporting_ids']
    subjects = sorted(manifest['sensitivity_ids'])
    assert len(subjects) == 18 and len(cohort) == 17 and set(subjects) - set(cohort) == {'S13'}
    index = json.loads((models / 'manifest.json').read_text())
    expected_hashes = {entry['path']: entry['sha256'] for entry in index['files']}
    sources = {f'pretrained/{subject}/word_predictions.csv': models / subject / 'word_predictions.csv'
               for subject in subjects}
    frozen = pd.concat([pd.read_csv(path) for path in sources.values()], ignore_index=True)
    frozen['correct'] = frozen.actual.eq(frozen.predicted)
    OUT.mkdir(parents=True, exist_ok=True)
    allpred=[];allsel=[];hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    parity=0;invariance=0
    for subject in subjects:
        base,signals,book,source_hashes=recover(subject, frozen, models, expected_hashes);hashes.update(source_hashes)
        options=direct_options(signals,book);labels=np.array([WORDS.index(w) for w in base.actual]);groups=base['round'].to_numpy()
        waves=np.vstack([s['emg_sequence'][:,0] for s in signals]);assert waves.shape==(24,96)
        previous=json.loads((models / subject / 'word_selection.json').read_text())
        for held in [1,2,3]:
            train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
            chosen=choose_policy(options,labels,train)
            assert chosen==next(s['direct_chosen'] for s in previous if s['held_round']==held)
            b=options[chosen][test]
            np.testing.assert_allclose(b,base.iloc[test][['score_'+w for w in WORDS]].to_numpy(float),rtol=1e-10,atol=1e-10)
            assert np.array_equal(b.argmax(1),np.array([WORDS.index(w) for w in base.iloc[test].predicted]));parity+=len(test)
            weight,counts,inner=select_weight(options,waves,labels,groups,train)
            # Deliberately alter every outer test label: selection must remain identical.
            altered=labels.copy();altered[test]=(altered[test]+3)%8
            test_weight,test_counts,test_inner=select_weight(options,waves,altered,groups,train)
            assert weight==test_weight and counts==test_counts and inner==test_inner;invariance+=1
            e,refs=emg_scores(waves,labels,train,test);combined=(1-weight)*norm(b)+weight*norm(e)
            if weight==0:assert np.array_equal(combined.argmax(1),b.argmax(1))
            allsel.append(dict(subject=subject,held_round=held,training_rounds=sorted(set(groups[train].tolist())),weight=weight,inner_correct=dict(zip(map(str,WEIGHTS),counts)),inner_folds=inner,belt_policy=chosen))
            np.savez_compressed(OUT/f'{subject}_round{held}_fusion.npz',emg_templates=refs,emg_weight=weight,belt_policy=chosen,words=np.array(WORDS))
            old=frozen[(frozen.subject==subject)&(frozen['round']==held)&(frozen['mode']=='combined')&(frozen.procedure=='v4_adaptive')].sort_values('position')
            assert old.position.tolist()==base.iloc[test].position.tolist()
            for j,ix in enumerate(test):
                r=base.iloc[ix];guesses={'belt_correlation':int(b[j].argmax()),'new_correlation_fusion':int(combined[j].argmax()),'emg_template_only':int(e[j].argmax())}
                for method,guess in guesses.items():
                    score=b[j] if method=='belt_correlation' else combined[j] if method=='new_correlation_fusion' else e[j]
                    allpred.append(dict(subject=subject,round=held,position=int(r.position),actual=r.actual,method=method,predicted=WORDS[guess],correct=WORDS[guess]==r.actual,emg_weight=weight,**{'score_'+w:float(score[k]) for k,w in enumerate(WORDS)}))
                o=old.iloc[j];allpred.append(dict(subject=subject,round=held,position=int(r.position),actual=r.actual,method='original_combined_hybrid',predicted=o.predicted,correct=o.predicted==r.actual,emg_weight=np.nan))
        pd.DataFrame(allpred).to_csv(OUT/'predictions.csv',index=False)
        (OUT/'fold_selections.json').write_text(json.dumps(allsel,indent=2),encoding='utf-8')
        part=pd.DataFrame(allpred);part=part[part.subject==subject].groupby('method').correct.agg(['sum','count'])
        print(subject,'belt',int(part.loc['belt_correlation','sum']),'new fusion',int(part.loc['new_correlation_fusion','sum']),'/24',flush=True)
    predictions=pd.DataFrame(allpred)
    table=predictions.groupby(['subject','method']).correct.mean().unstack()*100
    table['new_minus_belt_pp']=table.new_correlation_fusion-table.belt_correlation
    table['new_minus_old_combined_pp']=table.new_correlation_fusion-table.original_combined_hybrid
    table.to_csv(OUT/'per_recording_results.csv')
    summary=[]
    for name,ids in [('Primary: S13 excluded',cohort),('Sensitivity: all 18',subjects)]:
        selected=predictions[predictions.subject.isin(ids)]
        for method,q in selected.groupby('method'):
            acc=q.groupby('subject').correct.mean()*100
            summary.append(dict(cohort=name,method=method,n_recordings=len(ids),correct=int(q.correct.sum()),trials=len(q),accuracy_percent=float(acc.mean()),SD_percent=float(acc.std(ddof=1))))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'summary.csv',index=False)
    main=summary[summary.cohort=='Primary: S13 excluded'].set_index('method')
    assert main.loc['belt_correlation','correct']==342 and main.loc['original_combined_hybrid','correct']==317
    select=pd.DataFrame([{'subject':s['subject'],'held_round':s['held_round'],'EMG_weight':s['weight']} for s in allsel]);select.to_csv(OUT/'selected_weights.csv',index=False)
    q=table.loc[cohort];delta=q.new_minus_belt_pp
    (OUT/'RESULTS.md').write_text('# Correlation-fusion experiment\n\n'+summary.to_markdown(index=False,floatfmt='.3f')+'\n\n## Per-ID reporting cohort\n\n'+q.to_markdown(floatfmt='.3f')+'\n\nNew vs belt: '+str(int((delta>1e-8).sum()))+' improved, '+str(int((delta<-1e-8).sum()))+' worsened, '+str(int((abs(delta)<=1e-8).sum()))+' tied.\n\nWeights selected using training rounds only. Zero EMG weight was chosen in '+str(int(((select.EMG_weight==0)&select.subject.isin(cohort)).sum()))+' of 51 primary folds.\n\nThis is retrospective development evaluation, with three rounds and only 16 training trials per outer fold. It is not an independent new-session or live-device validation. S13 exclusion is post hoc. Tables summarize recording IDs, including repeat recordings. No significance claim is made.\n',encoding='utf-8')
    # Rehash frozen bundles after all computations; ensure no source/model mutation.
    for path,h in hashes.items():assert hashlib.sha256((release_root/path).read_bytes()).hexdigest()==h
    status=dict(complete=True,n_ids=18,n_primary=17,belt_score_prediction_parity_trials=parity,outer_test_label_invariance_folds=invariance,raw_samples_opened=False,all_source_hashes_unchanged=True,seconds=time.monotonic()-started,source_sha256=hashes)
    (OUT/'verification.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True);print('VERIFIED',parity,'baseline trials;',invariance,'outer-label-invariance checks',flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.release_root, args.output)
