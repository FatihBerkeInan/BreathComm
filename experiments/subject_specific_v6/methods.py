"""Small-data subject-specific challengers, fitted using training trials only."""
import numpy as np
from scipy import signal,ndimage,special
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from numba import njit
import breath
from itertools import combinations

WORDS=breath.WORDS
DEPTH={'S':.75,'M':1.25,'D':1.75}


def standard(x):return (x-np.mean(x,axis=0))/(np.std(x,axis=0)+1e-8)


def normalize(x):return (x-x.mean(axis=-1,keepdims=True))/(x.std(axis=-1,keepdims=True)+1e-8)


def waveform(s,n=64):
    t=s['time'];y=ndimage.gaussian_filter1d(s['belt_rawlow'],2)
    y=np.interp(np.linspace(t[0],t[-1],n),t,y);y=standard(y)
    return np.column_stack([y,.35*standard(np.gradient(y))])


def adaptive_candidates(s):
    t=s['time'];dt=np.median(np.diff(t));y=ndimage.gaussian_filter1d(s['belt_rawlow'],.10/dt)
    base=ndimage.percentile_filter(y,percentile=10,size=max(3,int(4/dt)|1),mode='nearest')
    positive=np.maximum(y-base,0);scale=max(np.percentile(positive,95),1e-8);z=positive/scale
    peaks,props=signal.find_peaks(z,prominence=.12,distance=max(1,round(.5/dt)),width=max(1,round(.15/dt)))
    if len(peaks)>6:peaks=np.sort(peaks[np.argsort(props['prominences'])[-6:]])
    out=[]
    for peak in peaks:
        # Hysteresis boundaries on local excursion; cap the search at nearby valleys.
        a=peak;b=peak;threshold=max(.04,.12*z[peak])
        while a>0 and z[a-1]>threshold and t[peak]-t[a]<4:a-=1
        while b<len(z)-1 and z[b+1]>threshold and t[b]-t[peak]<4:b+=1
        if b<=a:continue
        out.append(dict(peak=float(t[peak]),onset=float(t[a]),offset=float(t[b]),a=int(a),b=int(b),height=float(z[peak]),anchor_width=float(t[b]-t[a])))
    return out


def detect(s,kind):return adaptive_candidates(s) if kind=='adaptive' else breath.candidates(s,'Belt')


def relative_breath_features(s,e):
    x=breath.breath_features(s,e,'Belt')
    # Discard absolute log amplitude/area; retain widths and relative shape.
    return np.r_[x[:2],x[4:]]


class Ordinal:
    def fit(self,X,y):
        self.models=[]
        for threshold in [0,1]:
            z=np.asarray(y)>threshold
            if len(np.unique(z))==1:self.models.append(float(z[0]))
            else:self.models.append(make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(X,z))
        return self
    def probabilities(self,X):
        q=np.column_stack([np.full(len(X),m) if isinstance(m,float) else m.predict_proba(X)[:,1] for m in self.models])
        q=np.sort(q,axis=1)[:,::-1]
        return np.maximum(np.column_stack([1-q[:,0],q[:,0]-q[:,1],q[:,1]]),1e-6)


class DurationDecoder:
    def __init__(self,detector='adaptive',ordinal=True,timing_weight=1.):self.detector,self.ordinal,self.timing_weight=detector,ordinal,timing_weight
    def fit(self,rows,book):
        self.book=book;X=[];depth=[];length=[];expected=[];observed=[]
        for row in rows:
            s=row['signal'];events=detect(s,self.detector);template=book[row['word']]
            chosen=breath.training_assignment(dict(s,template=template),events)
            if chosen is None:continue
            e=[events[i] for i in chosen];b=template['breaths']
            for j,event in enumerate(e):
                X.append(relative_breath_features(s,event));depth.append(breath.DEPTH[b[j]['depth']]);length.append(breath.LENGTH[b[j]['length']])
            expected.append(self.expected(template));observed.append(self.observed(e))
        self.n=len(X)
        if not X:return self
        X=np.array(X)
        self.depth=Ordinal().fit(X,depth) if self.ordinal else breath.classifier(X,np.array(depth),'logistic_regularized')
        self.length=Ordinal().fit(X,length) if self.ordinal else breath.classifier(X,np.array(length),'logistic_regularized')
        a=np.array(expected);b=np.array(observed)
        self.timing=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(a,b)
        residual=b-self.timing.predict(a)
        self.sigma=np.maximum(1.4826*np.median(np.abs(residual-np.median(residual,0)),axis=0),[.25]*3+[.3]*2+[.3]*2)
        return self
    @staticmethod
    def expected(template):
        b=template['breaths'];return np.r_[[v['inspiration_s'] for v in b],[b[j]['inactive_s'] for j in [0,1]],[b[j+1]['start']+.5*b[j+1]['inspiration_s']-b[j]['start']-.5*b[j]['inspiration_s'] for j in [0,1]]]
    @staticmethod
    def observed(e):return np.r_[[v['offset']-v['onset'] for v in e],[max(0,e[j+1]['onset']-e[j]['offset']) for j in [0,1]],[e[j+1]['peak']-e[j]['peak'] for j in [0,1]]]
    def scores(self,signals):
        output=[]
        for s in signals:
            events=detect(s,self.detector);options=breath.triplets(events)
            if not self.n or not options:output.append(np.zeros(8));continue
            X=np.vstack([relative_breath_features(s,e) for e in events]);pd=self.depth.probabilities(X) if self.ordinal else breath.probabilities(self.depth,X);pl=self.length.probabilities(X) if self.ordinal else breath.probabilities(self.length,X)
            observed=np.array([self.observed([events[i] for i in option]) for option in options]);word_scores=[]
            for word in WORDS:
                b=self.book[word]['breaths'];target=self.timing.predict([self.expected(self.book[word])])[0];cost=np.log1p(((observed-target)/self.sigma)**2).sum(1)/2
                cats=np.array([sum(np.log(pd[index,breath.DEPTH[b[j]['depth']]]+1e-8)+np.log(pl[index,breath.LENGTH[b[j]['length']]]+1e-8) for j,index in enumerate(option)) for option in options])
                word_scores.append(special.logsumexp(cats-self.timing_weight*cost)-np.log(len(options)))
            output.append(word_scores)
        return normalize(np.array(output))


@njit(cache=True)
def band_dtw(a,b,radius):
    n=len(a);prev=np.full(n+1,1e20);prev[0]=0.
    for i in range(n):
        cur=np.full(n+1,1e20)
        for j in range(max(0,i-radius),min(n,i+radius+1)):
            cost=np.abs(a[i]-b[j]).mean();cur[j+1]=cost+min(cur[j],prev[j],prev[j+1])
        prev=cur
    return prev[n]/n


class Matcher:
    def __init__(self,radius=0,shift=0):self.radius,self.shift=radius,shift
    def fit(self,rows,book):
        self.X=np.array([waveform(r['signal']) for r in rows]);self.y=np.array([WORDS.index(r['word']) for r in rows]);return self
    def scores(self,signals):
        out=[]
        for s in signals:
            x=waveform(s);dist=[]
            for train in self.X:
                best=1e20
                for shift in range(-self.shift,self.shift+1):
                    moved=np.column_stack([np.interp(np.arange(len(x))+shift,np.arange(len(x)),x[:,j]) for j in range(2)])
                    distance=band_dtw(moved,train,self.radius) if self.radius else np.abs(moved-train).mean()
                    best=min(best,distance)
                dist.append(best)
            dist=np.array(dist);out.append([-dist[self.y==c].mean() for c in range(8)])
        return normalize(np.array(out))


class RocketStyle:
    """Independent compact ROCKET-style transform, not an official MiniRocket port."""
    def __init__(self,alpha=10,augment=False):self.alpha,self.augment=alpha,augment
    def fit(self,rows,book):
        rng=np.random.default_rng(608);self.kernels=[]
        for k in range(256):
            length=int(rng.choice([7,9,11]));w=rng.normal(size=length);w-=w.mean();d=int(rng.choice([1,2,4]));bias=float(rng.uniform(-1,1));self.kernels.append((w,d,bias,k%2))
        X=np.array([waveform(r['signal']) for r in rows]);y=np.array([WORDS.index(r['word']) for r in rows])
        if self.augment:
            arrays=[X];labels=[y]
            for shift in [-1,1]:
                moved=np.stack([np.column_stack([np.interp(np.arange(64)+shift,np.arange(64),v[:,j]) for j in range(2)]) for v in X]);arrays.append(moved+rng.normal(0,.025,moved.shape));labels.append(y)
            X=np.concatenate(arrays);y=np.concatenate(labels)
        self.model=make_pipeline(StandardScaler(),Ridge(alpha=self.alpha)).fit(self.transform(X),np.eye(8)[y]);return self
    def transform(self,X):
        values=[]
        for w,d,bias,ch in self.kernels:
            offsets=np.arange(len(w))*d;starts=np.arange(64-offsets[-1]);v=np.einsum('ntk,k->nt',X[:,starts[:,None]+offsets,ch],w)+bias
            values.extend([(v>0).mean(1),v.max(1),v.mean(1)])
        return np.array(values).T
    def scores(self,signals):return normalize(self.model.predict(self.transform(np.array([waveform(s) for s in signals]))))


class MiniRocketStyle:
    """Independent reduced-size fixed-kernel PPV transform inspired by MiniRocket."""
    def __init__(self,alpha=10):self.alpha=alpha
    @staticmethod
    def responses(X,kernel,dilation,ch):
        offsets=np.arange(9)*dilation;starts=np.arange(64-offsets[-1]);return np.einsum('ntk,k->nt',X[:,starts[:,None]+offsets,ch],kernel)
    def fit(self,rows,book):
        X=np.array([waveform(r['signal']) for r in rows]);self.kernels=[];rng=np.random.default_rng(609)
        for positive in combinations(range(9),3):
            kernel=-np.ones(9);kernel[list(positive)]=2
            for dilation in [1,2,4]:
                for ch in [0,1]:
                    response=self.responses(X,kernel,dilation,ch);bias=np.quantile(response[rng.integers(len(X))],[.1,.3,.5,.7,.9]);self.kernels.append((kernel,dilation,ch,bias))
        self.model=make_pipeline(StandardScaler(),Ridge(alpha=self.alpha)).fit(self.transform(X),np.eye(8)[[WORDS.index(r['word']) for r in rows]]);return self
    def transform(self,X):
        return np.concatenate([(self.responses(X,k,d,ch)[:,:,None]>bias).mean(1) for k,d,ch,bias in self.kernels],axis=1)
    def scores(self,signals):return normalize(self.model.predict(self.transform(np.array([waveform(s) for s in signals]))))


class EventMatcher:
    def __init__(self,detector='default',timing=True):self.detector,self.timing=detector,timing
    def vector(self,s,events,option):
        e=[events[i] for i in option];y=s['belt_rawlow'];base=np.percentile(y,10);height=np.array([max(0,y[v['a']:v['b']+1].max()-base) for v in e]);area=np.array([np.trapz(np.maximum(y[v['a']:v['b']+1]-base,0),s['time'][v['a']:v['b']+1]) for v in e]);width=np.array([v['anchor_width'] for v in e]);peaks=np.array([v['peak'] for v in e]);gaps=np.array([max(0,e[j+1]['onset']-e[j]['offset']) for j in [0,1]])
        # Retain relative amplitudes while handling arbitrary sensor gain.
        relative=np.r_[height/(height.mean()+1e-8),area/(area.mean()+1e-8)]
        temporal=np.r_[peaks/s['duration'],width/s['duration'],gaps/s['duration']]
        return np.r_[relative*(.5 if self.timing else 1.),temporal*(2. if self.timing else 1.)]
    def fit(self,rows,book):
        X=[];labels=[]
        for row in rows:
            s=row['signal'];events=detect(s,self.detector);option=breath.training_assignment(dict(s,template=book[row['word']]),events)
            if option is None:continue
            X.append(self.vector(s,events,option));labels.append(WORDS.index(row['word']))
        self.X=np.array(X);self.y=np.array(labels);return self
    def scores(self,signals):
        out=[]
        for s in signals:
            events=detect(s,self.detector);options=breath.triplets(events)
            if not len(self.X) or not options:out.append(np.zeros(8));continue
            X=np.array([self.vector(s,events,o) for o in options]);distance=np.abs(X[:,None]-self.X[None]).mean(2)
            values=[]
            for c in range(8):
                d=distance[:,self.y==c];values.append(-d.mean(1).min() if d.shape[1] else -5.)
            out.append(values)
        return normalize(np.array(out))


@njit(cache=True)
def semi_markov_path(emissions,means,sigmas):
    states,n=emissions.shape;dp=np.full((states+1,n+1),-1e20);dp[0,0]=0.
    for state in range(states):
        prefix=np.zeros(n+1)
        for t in range(n):prefix[t+1]=prefix[t]+emissions[state,t]
        for end in range(1,n+1):
            for duration in range(1,end+1):
                before=end-duration
                if dp[state,before]<-1e19:continue
                duration_cost=.5*((duration-means[state])/sigmas[state])**2
                value=dp[state,before]+prefix[end]-prefix[before]-duration_cost
                if value>dp[state+1,end]:dp[state+1,end]=value
    return dp[states,n]/n


class SemiMarkov:
    """Seven ordered rest/breath states with explicit duration distributions."""
    def __init__(self,slack=.4):self.slack=slack
    @staticmethod
    def curve(s):
        y=s['belt_rawlow'];q=np.percentile(y,[10,95]);z=(y-q[0])/max(q[1]-q[0],1e-8)
        return np.interp(np.linspace(s['time'][0],s['time'][-1],48),s['time'],z)
    def fit(self,rows,book):
        self.book=book;amplitude=[];target=[];ratios=[];gaps=[];delays=[];rest=[]
        for row in rows:
            s=row['signal'];events=detect(s,'adaptive');template=book[row['word']];choice=breath.training_assignment(dict(s,template=template),events)
            if choice is None:continue
            chosen=[events[i] for i in choice];y=s['belt_rawlow'];q=np.percentile(y,[10,95]);z=(y-q[0])/max(q[1]-q[0],1e-8);largest=max(DEPTH[b['depth']] for b in template['breaths'])
            for e,b in zip(chosen,template['breaths']):
                amplitude.append(float(np.mean(z[e['a']:e['b']+1])));target.append(DEPTH[b['depth']]/largest);ratios.append(e['anchor_width']/b['inspiration_s'])
            for j in [0,1]:gaps.append(max(0,chosen[j+1]['onset']-chosen[j]['offset'])/max(.2,template['breaths'][j]['inactive_s']))
            delays.append(chosen[0]['onset']);rest.extend(z[z<.15].tolist())
        self.scale=float(np.median(np.array(amplitude)/(np.array(target)+1e-8))) if amplitude else .5
        self.width_ratio=float(np.clip(np.median(ratios),.3,2.)) if ratios else 1.
        self.gap_ratio=float(np.clip(np.median(gaps),.3,2.)) if gaps else 1.
        self.delay=float(np.clip(np.median(delays),.05,1.)) if delays else .2
        self.noise=max(.15,float(np.std(rest))) if rest else .15
        return self
    def scores(self,signals):
        out=[]
        for s in signals:
            z=self.curve(s);duration=s['duration'];dt=duration/48;values=[]
            for word in WORDS:
                b=self.book[word]['breaths'];largest=max(DEPTH[v['depth']] for v in b)
                means=np.array([self.delay,b[0]['inspiration_s']*self.width_ratio,b[0]['inactive_s']*self.gap_ratio,b[1]['inspiration_s']*self.width_ratio,b[1]['inactive_s']*self.gap_ratio,b[2]['inspiration_s']*self.width_ratio,b[2]['inactive_s']])
                means=np.maximum(1.,means/means.sum()*48);sigmas=np.maximum(2.,self.slack*means)
                levels=np.array([0,self.scale*DEPTH[b[0]['depth']]/largest,0,self.scale*DEPTH[b[1]['depth']]/largest,0,self.scale*DEPTH[b[2]['depth']]/largest,0]);variances=np.array([self.noise,.30,self.noise,.30,self.noise,.30,self.noise])
                emissions=-.5*((z[None]-levels[:,None])/variances[:,None])**2-np.log(variances[:,None])
                values.append(semi_markov_path(emissions,means,sigmas))
            out.append(values)
        return normalize(np.array(out))


SPECS={
 'shape_l1':('match',0,0),'shape_shift':('match',0,2),'shape_dtw1':('match',1,0),'shape_dtw2':('match',2,0),
 'duration_default':('duration','default',False,1.),'duration_adaptive':('duration','adaptive',False,1.),
 'ordinal_adaptive':('duration','adaptive',True,1.),'ordinal_timing2':('duration','adaptive',True,2.),
 'hsmm_tight':('hsmm',.3),'hsmm_loose':('hsmm',.6),
 'rocket_ridge1':('rocket',1,False),'rocket_ridge10':('rocket',10,False),'rocket_augmented':('rocket',10,True),
 'minirocket_ridge1':('minirocket',1),'minirocket_ridge10':('minirocket',10),
 'event_default_timing':('events','default',True),'event_adaptive_timing':('events','adaptive',True),'event_relative':('events','default',False)}


def make(name):
    spec=SPECS[name]
    if spec[0]=='match':return Matcher(*spec[1:])
    if spec[0]=='duration':return DurationDecoder(*spec[1:])
    if spec[0]=='hsmm':return SemiMarkov(*spec[1:])
    if spec[0]=='minirocket':return MiniRocketStyle(*spec[1:])
    if spec[0]=='events':return EventMatcher(*spec[1:])
    return RocketStyle(*spec[1:])
