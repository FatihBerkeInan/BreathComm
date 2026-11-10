"""Universal breath categories plus configured timing, normalized within a trial."""
import copy
import numpy as np
import breath
from scipy.special import logsumexp

CANDIDATES=[(kind,w) for kind in ['logistic_regularized','trees'] for w in [0.,.5,2.,8.]]


def template_unit(t):
    t=copy.deepcopy(t);duration=t['duration_s']
    for b in t['breaths']:
        for name in ['start','inspiration_s','inactive_s']:b[name]/=duration
    t['duration_s']=1.
    return t


def prepare(row,mode,codebook):
    sensor={'belt':'Belt','emg':'EMG','combined':'Belt + EMG'}[mode]
    s=row['signal'];events=breath.candidates(s,sensor);duration=s['duration']
    trial=dict(s,time=s['time']/duration,banks=dict(s['banks']))
    for name in ['belt_rawlow']:
        y=s[name];trial[name]=(y-np.percentile(y,10))/max(np.percentile(y,95)-np.percentile(y,10),1e-8)
    for name,y in s['banks'].items():trial['banks'][name]=(y-np.percentile(y,10))/max(np.percentile(y,95)-np.percentile(y,10),1e-8)
    for event in events:
        for key in ['peak','onset','offset','anchor_width']:event[key]/=duration
    X=np.vstack([breath.breath_features(trial,e,sensor) for e in events]) if events else np.empty((0,0))
    book={w:template_unit(t) for w,t in codebook.items()}
    # Word/template fields are exclusively read by supervised fitting, never decoding.
    return dict(trial=trial,events=events,X=X,book=book,sensor=sensor)


class StructuredModel:
    def fit(self,prepared,rows,indices,kind,weight):
        self._cache={}
        trials=[dict(p['trial'],word=r['word'],template=p['book'][r['word']]) for p,r in zip(prepared,rows)]
        self.model=breath.fit_model(trials,[p['events'] for p in prepared],[p['X'] for p in prepared],indices,kind,prepared[0]['sensor'])
        self.weight=weight
        if self.model['n_breaths']:
            expected=[];observed=[]
            for i in indices:
                assignment=breath.training_assignment(trials[i],prepared[i]['events'])
                if assignment is None:continue
                expected.append(breath.expected_timing(trials[i]['template']));observed.append(breath.measured_timing(prepared[i]['events'],assignment))
            a=np.array(expected).reshape(-1,3);b=np.array(observed).reshape(-1,3);residual=b-self.model['timing'].predict(a)
            self.model['sigma']=np.maximum(1.4826*np.median(np.abs(residual-np.median(residual,0)),axis=0),[.025,.03,.03])
        return self

    def predict_prepared(self,p):
        # Vectorized equivalent of breath.decode; cache evidence across weights.
        # Includes all configured words. The actual word/template is not passed.
        key=id(p)
        if key not in self._cache:
            options=breath.triplets(p['events'])
            if not self.model['n_breaths'] or not options:return 'UNDETECTED'
            option=np.asarray(options)
            pd=breath.probabilities(self.model['depth'],p['X']);pl=breath.probabilities(self.model['length'],p['X'])
            templates=[p['book'][w] for w in breath.WORDS]
            depths=np.array([[breath.DEPTH[b['depth']] for b in t['breaths']] for t in templates])
            lengths=np.array([[breath.LENGTH[b['length']] for b in t['breaths']] for t in templates])
            categories=np.zeros((8,len(option)))
            for j in range(3):
                categories+=np.log(pd[option[:,j]][:,depths[:,j]].T+1e-8)
                categories+=np.log(pl[option[:,j]][:,lengths[:,j]].T+1e-8)
            expected=np.array([breath.expected_timing(t) for t in templates])
            timing=self.model['timing'].predict(expected.reshape(-1,3)).reshape(8,2,3)
            observed=np.array([breath.measured_timing(p['events'],o) for o in options])
            difference=(observed[None]-timing[:,None])/self.model['sigma']
            cost=np.log1p(difference*difference).sum(axis=(2,3))/2
            self._cache[key]=(categories,cost)
        categories,cost=self._cache[key]
        scores=logsumexp(categories-self.weight*cost,axis=1)-np.log(categories.shape[1])
        return breath.WORDS[int(np.argmax(scores))]

    def predict(self,signal_data,codebook,mode):
        return self.predict_prepared(prepare({'signal':signal_data},mode,codebook))
