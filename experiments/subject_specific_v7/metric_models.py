"""Regularized small-sample belt classifiers. All fitted statistics use training rows."""
import numpy as np
from scipy import ndimage, linalg
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def normalize(x):
    return (x-x.mean(-1, keepdims=True))/(x.std(-1, keepdims=True)+1e-8)


def vector(s, representation):
    """Only belt and within-window relative time are inference inputs."""
    if representation == 'causal':
        # Match the original causal, round-filtered waveform representation.
        return s['belt_sequence'][::3].ravel()
    t = s['time']
    dt = np.median(np.diff(t))
    y = ndimage.gaussian_filter1d(s['belt_rawlow'], .10/dt, mode='nearest')
    q = np.percentile(y, [10, 90])
    z = (y-q[0])/max(q[1]-q[0], 1e-8)
    z = np.interp(np.linspace(t[0], t[-1], 48), t, z)
    if representation == 'robust':
        # Retain phase, relative peak height, baseline and distribution shape.
        return np.r_[z, .5*np.gradient(z)*8]
    # Cumulative excursion tolerates local noise without altering breath order.
    z = np.maximum(z, 0)
    mass = np.cumsum(z)/(z.sum()+1e-8)
    return np.r_[z/(np.sqrt(np.mean(z*z))+1e-8), mass*2]


SPECS = [(rep, kind) for rep in ['causal', 'robust', 'mass']
         for kind in ['ridge10', 'svm1', 'diag', 'covariance', 'nearest', 'quality']]


class MetricModel:
    def __init__(self, representation, kind):
        self.representation, self.kind = representation, kind

    def fit(self, signals, labels):
        self.labels = np.asarray(labels)
        self.scale = StandardScaler()
        X = np.array([vector(s, self.representation) for s in signals])
        # A variance floor avoids amplifying flat features with only 8-16 rows.
        self.scale.fit(X)
        self.scale.scale_ = np.maximum(self.scale.scale_, .25)
        self.X = self.scale.transform(X)
        self.means = np.array([self.X[self.labels == c].mean(0) for c in range(8)])
        self.quality = np.array([max(np.percentile(s['belt_rawlow'], 95)-
                                     np.percentile(s['belt_rawlow'], 5), 1.) for s in signals])
        if self.kind == 'ridge10':
            self.model = Ridge(alpha=10).fit(self.X, np.eye(8)[self.labels])
        elif self.kind == 'svm1':
            self.model = SVC(C=1, kernel='rbf', gamma='scale',
                             decision_function_shape='ovr').fit(self.X, self.labels)
        elif self.kind in ['diag', 'covariance']:
            residual = self.X-self.means[self.labels]
            dof = len(X)-8
            # With one example/class, use identity instead of zero residual variance.
            if dof:
                covariance = residual.T@residual/dof
                target = max(float(np.trace(covariance)/len(covariance)), .1)
                covariance = .2*covariance+.8*target*np.eye(len(covariance))
            else:
                covariance = np.eye(self.X.shape[1])
            if self.kind == 'diag':
                covariance = np.diag(np.diag(covariance))
            self.precision = linalg.inv(covariance)
        return self

    def scores(self, signals):
        X = self.scale.transform([vector(s, self.representation) for s in signals])
        if self.kind == 'ridge10':
            scores = self.model.predict(X)
        elif self.kind == 'svm1':
            scores = self.model.decision_function(X)
        elif self.kind in ['diag', 'covariance']:
            d = X[:, None]-self.means
            scores = -np.einsum('nci,ij,ncj->nc', d, self.precision, d)
        else:
            d = np.abs(X[:, None]-self.X).mean(-1)
            scores = []
            for c in range(8):
                ix = self.labels == c
                if self.kind == 'nearest':
                    scores.append(-d[:, ix].min(1))
                else:
                    # Soft weights, no rejected trials or label-dependent test filtering.
                    weights = np.sqrt(self.quality[ix])
                    weights = np.clip(weights/np.median(weights), .5, 2.)
                    scores.append(-np.average(d[:, ix], axis=1, weights=weights))
            scores = np.array(scores).T
        return normalize(scores)
