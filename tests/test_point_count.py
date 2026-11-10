import numpy as np
from analysis_p001.point_count_analysis import encode_window, POINT_COUNTS, dtw


def test_only_shape_resolution_changes_amplitude_statistics_are_preserved():
    phase=np.arange(240)/240
    values=np.column_stack([3*np.sin(phase*6*np.pi),4*np.cos(phase*6*np.pi)])
    reference=None
    for n in POINT_COUNTS:
        features,seq=encode_window(phase,values,n)
        assert len(features)==2*n+4
        assert seq.shape==(n,2)
        if reference is None:reference=features[-4:]
        np.testing.assert_allclose(features[-4:],reference)
        np.testing.assert_allclose(features[:-4].reshape(n,2),seq*np.sqrt(2))


def test_dtw_identity_and_symmetric_distance_at_every_resolution():
    phase=np.arange(240)/240
    values=np.column_stack([np.sin(phase*4*np.pi),np.cos(phase*4*np.pi)])
    for n in POINT_COUNTS:
        _,a=encode_window(phase,values,n)
        b=a*.8
        assert dtw(a,a)==0
        np.testing.assert_allclose(dtw(a,b),dtw(b,a),atol=1e-12)
