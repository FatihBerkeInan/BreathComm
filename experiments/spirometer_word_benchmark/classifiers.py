"""Matched, training-only word classifiers for measured or reconstructed waveforms."""
import numpy as np
from scipy import ndimage
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVC

KINDS = ['mean_l1', 'nearest_l1', 'ridge10', 'svm1', 'svm10', 'shift_l1']


def wave(t,y,start,end):
    # Full known word window, with the same transform for every sensor.
    mask=(t>=start)&(t<end)
    assert mask.sum()>=10, 'Incomplete word waveform'
    local=t[mask]-start
    z=np.interp(np.linspace(0,end-start,64),local,y[mask])
    z=ndimage.gaussian_filter1d(z,.5,mode='nearest')
    z=(z-z.mean())/(z.std()+1e-8)
    d=np.gradient(z)
    d=.35*(d-d.mean())/(d.std()+1e-8)
    return np.column_stack([z,d])


class WordClassifier:
    def __init__(self,kind):self.kind=kind
    def fit(self,X,y):
        self.X=np.asarray(X);self.y=np.asarray(y)
        if self.kind.startswith('ridge'):
            self.model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(self.X.reshape(len(X),-1),np.eye(8)[y])
        elif self.kind.startswith('svm'):
            self.model=make_pipeline(StandardScaler(),SVC(C=float(self.kind[3:]),kernel='rbf')).fit(self.X.reshape(len(X),-1),y)
        return self
    def predict(self,X):
        X=np.asarray(X)
        if self.kind.startswith('ridge'):return self.model.predict(X.reshape(len(X),-1)).argmax(1)
        if self.kind.startswith('svm'):return self.model.predict(X.reshape(len(X),-1))
        if self.kind=='shift_l1':
            distances=[]
            for x in X:
                options=[]
                for shift in [-2,-1,0,1,2]:
                    v=np.column_stack([np.interp(np.arange(64)+shift,np.arange(64),x[:,j]) for j in range(2)])
                    options.append(np.abs(v[None]-self.X).mean((1,2)))
                distances.append(np.min(options,axis=0))
            distances=np.array(distances)
        else:distances=np.abs(X[:,None]-self.X).mean((2,3))
        if self.kind=='nearest_l1':return self.y[distances.argmin(1)]
        return np.column_stack([distances[:,self.y==c].mean(1) for c in range(8)]).argmin(1)
