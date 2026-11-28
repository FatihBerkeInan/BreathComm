import os
"""Synthetic-only calibration regressions, isolated from real scores/recordings."""
from pathlib import Path
import tempfile,json
import numpy as np
from scipy import signal,ndimage
from core import Engine,FS,BOARD_FILE

def old_count(engine):
    """Previous implementation, retained here solely to reproduce the failures."""
    vals=np.asarray(engine.cal_y);rest=np.asarray(engine.rest)
    noise=max(1.,float(1.4826*np.median(np.abs(rest-np.median(rest)))))
    center=float(np.median(rest));direction=1 if np.percentile(vals,95)-center>=center-np.percentile(vals,5) else -1
    z=ndimage.gaussian_filter1d(vals*direction,3)
    peaks,props=signal.find_peaks(z,prominence=max(15.,6*noise,.2*np.ptp(z)),distance=60)
    return sum(engine.cal_t[-1]-engine.cal_t[p]>.5 and z[-1]<=z[p]-.75*prom
               for p,prom in zip(peaks,props['prominences']))

def exercise(root,*,rest_breathing=False,drift=0.,amplitudes=(500.,500.),period=4.,
             direction=1,noise=1.,single=False,flat=False,seed=3):
    rng=np.random.default_rng(seed);e=Engine(root,'synthetic');e.start('Synthetic player')
    previous_old_max=0;previous_count=0
    for index in range(0,int(34*FS),24):
        t=np.arange(index,index+24)/FS
        phase=e.phase;age=t-(e.phase_start if e.phase_start is not None else t[0])
        value=np.full(len(t),4000.)
        if rest_breathing and phase in ['idle','rest']:
            value+=direction*250*np.sin(np.pi*t/4)**2
        if phase=='calibrate':
            value+=direction*drift*age
            if not flat:
                for j,amp in enumerate(amplitudes[:1] if single else amplitudes):
                    x=(age-(.5+j*(period+.5)))/period
                    value+=direction*amp*np.where((x>=0)&(x<=1),np.sin(np.pi*np.clip(x,0,1))**2,0)
        value+=rng.normal(0,noise,len(t))
        e.push(np.column_stack([t,np.zeros(len(t)),np.zeros(len(t)),value]))
        assert e.breath_count>=previous_count,'A previously completed breath was forgotten'
        previous_count=e.breath_count
        if len(e.cal_y)>100:previous_old_max=max(previous_old_max,old_count(e))
        if e.phase=='countdown' or (e.phase=='idle' and e.pending_name is None and e.attempt is None):break
    snapshot=dict(phase=e.phase,breaths=e.breath_count,calibration=e.calibration,
                  previous_detector_max=previous_old_max,events=list(e.events))
    if e.attempt:e.abort('End of isolated synthetic calibration test.')
    assert not (Path(root)/BOARD_FILE).exists()
    return e,snapshot

def run():
    temp_root=Path(os.environ.get('BREATHCOMM_TEST_TMP', tempfile.gettempdir()))
    cases=[('positive',{}),('negative',{'direction':-1}),
           ('breathing_during_settle',{'rest_breathing':True,'amplitudes':(350.,350.)}),
           ('changing_exhalation_baseline',{'drift':10.,'amplitudes':(180.,180.),'period':3.}),
           ('unequal_breaths',{'amplitudes':(80.,800.),'period':3.}),
           ('very_unequal_breaths',{'amplitudes':(20.,800.),'period':3.}),
           ('small_clean_breaths',{'amplitudes':(20.,20.),'noise':.4}),
           ('slow_breaths',{'period':8.})]
    report={}
    with tempfile.TemporaryDirectory(prefix='breathcomm_calibration_test_',dir=temp_root) as folder:
        root=Path(folder);assert root.resolve().is_relative_to(temp_root.resolve())
        for name,options in cases:
            e,out=exercise(root/name,**options)
            assert out['phase']=='countdown' and out['breaths']==2,(name,out)
            assert out['calibration']['detection_method']=='raw-jitter-local-return-v2'
            report[name]='PASS'
            if name in ['breathing_during_settle','changing_exhalation_baseline']:
                assert out['previous_detector_max']<2,(name,out)
        for name,options in [('flat',{'flat':True}),('drift_only',{'flat':True,'drift':10.}),
                             ('one_breath',{'single':True})]+[(f'noise_only_{seed}',{'flat':True,'noise':40.,'seed':seed}) for seed in [3,11,19]]:
            e,out=exercise(root/name,**options)
            assert out['phase']=='idle' and out['calibration'] is None,(name,out)
            assert any(v['type']=='error' for v in out['events'])
            e.start('Retry without reconnecting');assert e.pending_name=='Retry without reconnecting'
            report[name]='rejected; retry available'
        metadata=next((root/'flat'/'attempts').glob('*/metadata.json'))
        assert json.loads(metadata.read_text())['status']=='aborted'
    print(json.dumps({'status':'PASS','data':'synthetic only','cases':report},indent=2))

if __name__=='__main__':run()
