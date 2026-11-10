import numpy as np
import pytest
from analysis_p001.belt_feature_analysis import extract_features


def pulse_train():
    t=np.arange(0,12,.05)
    y=sum(a*np.exp(-.5*((t-center)/width)**2)
          for a,center,width in [(1,1.5,.3),(.5,5,.5),(1.5,9,.7)])
    return t,y


def test_belt_features_recover_amplitude_order_and_durations():
    t,y=pulse_train()
    features,events,_=extract_features(t,y,1.)
    assert len(events)==3
    assert features['described_breath_count']==3
    assert features['breath3_amplitude_cal']>features['breath1_amplitude_cal']>features['breath2_amplitude_cal']
    assert features['breath3_duration_s']>features['breath2_duration_s']>features['breath1_duration_s']
    assert features['pair1_inactive_gap_s']>0
    assert features['pair2_inactive_gap_s']>0
    for e in events:
        assert e['onset_index']<e['peak_index']<e['offset_index']
        assert e['area_cal_s']>0
    assert all(np.isfinite(list(features.values())))


def test_calibration_scaling_and_clock_origin_do_not_change_features():
    t,y=pulse_train()
    a,_,_=extract_features(t,y,1.)
    b,_,_=extract_features(t+1000,7*y,7.)
    assert a.keys()==b.keys()
    for key in a:
        assert a[key]==pytest.approx(b[key],abs=1e-7),key


def test_flat_signal_has_no_invented_breaths_and_explicit_missing_flags():
    t=np.arange(0,12,.05)
    f,events,_=extract_features(t,np.zeros_like(t),1.)
    assert events==[]
    assert f['described_breath_count']==0
    for i in (1,2,3):
        assert f[f'breath{i}_detected']==0
        assert f[f'breath{i}_duration_s']==0
    assert np.isfinite(list(f.values())).all()
