"""A single fitted system with belt, EMG and combined modes.

`stable` reproduces the previously saved pipelines. `adaptive` tests additional
component combinations chosen on training rounds only. Quality flags are reported;
raw clipping is never 'repaired' and no trial is silently dropped.
"""
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
import breath

WORDS=breath.WORDS
WEIGHTS=[0.,.1,.25,.5,.75,1.]


def normalize(scores):
    return (scores-scores.mean(-1,keepdims=True))/(scores.std(-1,keepdims=True)+1e-8)


def match_scores(train_sequences,labels,test_sequences):
    # Radius-zero L1 distance preserves all relative breath/pausing times.
    distances=np.mean(np.abs(np.asarray(test_sequences)[:,None]-np.asarray(train_sequences)[None,:]),axis=(2,3))/2
    return normalize(np.column_stack([-distances[:,labels==c].mean(1) for c in range(8)]))


def mix(a,b,weight,valid=None):
    result=(1-weight)*a+weight*b
    return np.where(np.asarray(valid)[:,None],result,a) if valid is not None else result


class Components:
    def fit(self,signals,labels,codebook,specs):
        self.labels=np.array([WORDS.index(w) for w in labels]);self.signals=signals
        self.codebook=codebook;self.specs=specs;self.emg_models=[]
        for j in range(3):
            X=np.vstack([s['emg_vectors'][j] for s in signals]);scale=StandardScaler().fit(X)
            x=scale.transform(X);coef=np.linalg.solve(x@x.T+10*np.eye(len(x)),np.eye(8)[self.labels])
            self.emg_models.append((scale,x,coef))
        self.breath_models={}
        trials=[dict(s,word=w,template=codebook[w]) for s,w in zip(signals,labels)]
        for key,sensor in [('C','Belt'),('D','Belt + EMG')]:
            events=[breath.candidates(s,sensor) for s in signals]
            features=[np.vstack([breath.breath_features(s,e,sensor) for e in es]) if es else np.empty((0,0)) for s,es in zip(signals,events)]
            self.breath_models[key]=breath.fit_model(trials,events,features,np.arange(len(trials)),specs[key]['kind'],sensor)
        return self

    def scores(self,signals):
        output={}
        output['B']=match_scores([s['belt_sequence'] for s in self.signals],self.labels,[s['belt_sequence'] for s in signals])
        output['F']=match_scores([s['emg_sequence'] for s in self.signals],self.labels,[s['emg_sequence'] for s in signals])
        scores=[]
        for j,(scale,x,coef) in enumerate(self.emg_models):
            z=scale.transform(np.vstack([s['emg_vectors'][j] for s in signals]));scores.append(normalize(z@x.T@coef))
        output['E']=normalize(np.mean(scores,axis=0))
        for key,sensor in [('C','Belt'),('D','Belt + EMG')]:
            post=[];valid=[]
            for s in signals:
                events=breath.candidates(s,sensor)
                features=np.vstack([breath.breath_features(s,e,sensor) for e in events]) if events else np.empty((0,0))
                word,p,_,_,_=breath.decode(self.breath_models[key],events,features,self.codebook,self.specs[key]['gap_weight'])
                post.append(p);valid.append(word!='UNDETECTED')
            output[key]=normalize(np.log(np.array(post)+1e-8));output[key+'_valid']=np.array(valid)
        return output


def choose_breath_spec(rows,codebook,sensor):
    labels=np.array([r['word'] for r in rows]);groups=np.array([r['round'] for r in rows])
    signals=[r['signal'] for r in rows];events=[breath.candidates(s,sensor) for s in signals]
    features=[np.vstack([breath.breath_features(s,e,sensor) for e in es]) if es else np.empty((0,0)) for s,es in zip(signals,events)]
    trials=[dict(s,word=w,template=codebook[w]) for s,w in zip(signals,labels)]
    choices=[]
    for kind in ['logistic_regularized','logistic','trees']:
        # A single fit supplies all timing-weight evaluations.
        count=np.zeros(3,int)
        for held in sorted(set(groups)):
            train=np.flatnonzero(groups!=held);test=np.flatnonzero(groups==held)
            model=breath.fit_model(trials,events,features,train,kind,sensor)
            for i in test:
                for k,w in enumerate([0.,.5,2.]):
                    count[k]+=int(breath.decode(model,events[i],features[i],codebook,w)[0]==labels[i])
        choices.extend((int(n),dict(kind=kind,gap_weight=w)) for n,w in zip(count,[0.,.5,2.]))
    return max(choices,key=lambda x:x[0])[1]


class System:
    def fit(self,rows,codebook):
        """Fit to at least two complete training rounds from ONE subject."""
        groups=np.array([r['round'] for r in rows]);labels=np.array([WORDS.index(r['word']) for r in rows])
        if len(set(groups))<2:raise ValueError('At least two training rounds are required for selection')
        specs={'C':choose_breath_spec(rows,codebook,'Belt'),'D':choose_breath_spec(rows,codebook,'Belt + EMG')}
        inner={key:[] for key in ['B','E','F','C','D','C_valid','D_valid']};truth=[]
        for held in sorted(set(groups)):
            train=[r for r in rows if r['round']!=held];test=[r for r in rows if r['round']==held]
            model=Components().fit([r['signal'] for r in train],[r['word'] for r in train],codebook,specs)
            values=model.scores([r['signal'] for r in test])
            for key in inner:inner[key].append(values[key])
            truth.extend(WORDS.index(r['word']) for r in test)
        values={key:np.concatenate(v) for key,v in inner.items()};truth=np.array(truth)
        def best_weight(a,b,valid=None):
            return max(WEIGHTS,key=lambda w:int((mix(a,b,w,valid).argmax(1)==truth).sum()))
        wb=best_weight(values['B'],values['C'],values['C_valid'])
        wd=best_weight(values['B'],values['D'],values['D_valid'])
        we=best_weight(values['E'],values['F'])
        self.config=dict(breath_specs=specs,belt_breath_weight=wb,combined_breath_weight=wd,emg_elastic_weight=we)
        H=mix(values['B'],values['C'],wb,values['C_valid'])
        J=mix(values['E'],values['F'],we)
        K=mix(values['B'],values['D'],wd,values['D_valid'])
        # A compact, declared recipe list avoids an unconstrained five-way stack.
        recipes=[('belt_hybrid',0.),('joint_breath',0.),('belt_only',0.)]
        recipes += [('belt_emg',w) for w in [.1,.25,.5,.75]]
        recipes += [('belt_joint_breath',w) for w in [.1,.25,.5]]
        recipes += [('joint_emg',w) for w in [.1,.25]]
        def candidate(recipe):
            name,w=recipe
            if name=='belt_hybrid':return H
            if name=='joint_breath':return K
            if name=='belt_only':return values['B']
            if name=='belt_emg':return mix(H,J,w)
            if name=='belt_joint_breath':return mix(H,values['D'],w,values['D_valid'])
            if name=='joint_emg':return mix(K,J,w)
        recipe=max(recipes,key=lambda r:int((candidate(r).argmax(1)==truth).sum()))
        self.config['adaptive_combined_recipe']=recipe
        self.model=Components().fit([r['signal'] for r in rows],[r['word'] for r in rows],codebook,specs)
        return self

    def all_scores(self,signals):
        """Return six outputs from the SAME extraction path and fitted components."""
        v=self.model.scores(signals);c=self.config
        H=mix(v['B'],v['C'],c['belt_breath_weight'],v['C_valid'])
        J=mix(v['E'],v['F'],c['emg_elastic_weight'])
        K=mix(v['B'],v['D'],c['combined_breath_weight'],v['D_valid'])
        name,w=c['adaptive_combined_recipe']
        if name=='belt_hybrid':combined=H
        elif name=='joint_breath':combined=K
        elif name=='belt_only':combined=v['B']
        elif name=='belt_emg':combined=mix(H,J,w)
        elif name=='belt_joint_breath':combined=mix(H,v['D'],w,v['D_valid'])
        else:combined=mix(K,J,w)
        return {'stable_belt':H,'stable_emg':v['E'],'stable_combined':K,
                'adaptive_belt':H,'adaptive_emg':J,'adaptive_combined':combined}

    def predict(self,signal,mode='belt',strategy='adaptive'):
        values=self.all_scores([signal])[strategy+'_'+mode][0]
        return dict(word=WORDS[int(values.argmax())],word_scores=dict(zip(WORDS,values.tolist())),
                    estimated_probabilities=dict(zip(WORDS,softmax(values).tolist())),quality=signal['quality'])
