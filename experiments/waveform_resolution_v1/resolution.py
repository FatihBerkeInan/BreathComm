"""Encode the original 20 Hz word waveform directly, before 32-point compression."""
import numpy as np
from baseline import normalize,mix,WORDS

VARIANTS=['legacy_32_to_96','direct_32','direct_48','direct_64','direct_96',
          'direct_128','direct_192','direct_240','native_20hz']


def encode(signal,variant):
    if variant=='legacy_32_to_96':return signal['belt_sequence']
    if variant=='native_20hz':return signal['belt20_phase'],signal['belt20_shape']
    count=int(variant.split('_')[1])
    # Every count starts from original 20 Hz values, never the 32-point curve.
    return np.column_stack([np.interp(np.linspace(0,1,count),signal['belt20_phase'],
                                     signal['belt20_shape'][:,j]) for j in range(2)])


def distance(a,b,variant):
    if variant!='native_20hz':return float(np.mean(np.abs(a-b))/2)
    ta,xa=a;tb,xb=b
    # Compare on both native phase grids; each recorded 20 Hz sample contributes.
    b_at_a=np.column_stack([np.interp(ta,tb,xb[:,j]) for j in range(2)])
    a_at_b=np.column_stack([np.interp(tb,ta,xa[:,j]) for j in range(2)])
    return float((np.mean(np.abs(xa-b_at_a))+np.mean(np.abs(xb-a_at_b)))/4)


def distance_matrix(signals,variant):
    encoded=[encode(s,variant) for s in signals]
    result=np.zeros((len(signals),len(signals)))
    for i in range(len(signals)):
        for j in range(i):result[i,j]=result[j,i]=distance(encoded[i],encoded[j],variant)
    return result


def scores_from_distances(distances,labels,train,test):
    d=distances[np.ix_(test,train)]
    return normalize(np.column_stack([-d[:,labels[train]==c].mean(1) for c in range(8)]))


def waveform_scores(training_signals,labels,signals,variant):
    a=[encode(s,variant) for s in training_signals]
    b=[encode(s,variant) for s in signals]
    distances=np.array([[distance(x,y,variant) for y in a] for x in b])
    labels=np.asarray(labels)
    return normalize(np.column_stack([-distances[:,labels==c].mean(1) for c in range(8)]))


def predict_bundle(bundle,signals,variant=None,policy='selected'):
    choice=variant or bundle[policy]
    values=bundle['baseline'].model.scores(signals)
    b=waveform_scores(bundle['baseline'].model.signals,bundle['baseline'].model.labels,signals,choice)
    return mix(b,values['C'],bundle['weights'][choice],values['C_valid'])
