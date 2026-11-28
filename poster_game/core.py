"""Poster breathing game: fixed target, calibration, scoring and durable local records."""
from pathlib import Path
from datetime import datetime,timezone
import csv,json,os,uuid,unicodedata
import numpy as np
from scipy import signal,ndimage
from scipy.interpolate import PchipInterpolator

VERSION='poster-race-dynamic-v2'
BOARD_FILE='leaderboard_dynamic_v2.json'
DURATION=20.
FS=1200.
GRID=np.arange(0,DURATION,.02)
# Fixed asymmetric course: partial releases, small reversals and brief plateaus.
PATTERN=[(0.,0.),(2.,0.),(3.5,.55),(4.1,.55),(5.3,.20),
         (6.5,.85),(7.,.85),(8.8,.10),(9.6,.42),(10.4,.25),
         (12.,1.),(12.6,1.),(13.9,.48),(14.7,.68),(16.2,.08),
         (17.,.32),(18.,0.),(20.,0.)]
_CURVE=PchipInterpolator(*np.asarray(PATTERN).T,extrapolate=False)


def target(t):
    t=np.asarray(t,dtype=float)
    return np.where((t>=0)&(t<=DURATION),_CURVE(np.clip(t,0,DURATION)),0.)


def identity(name):
    return ' '.join(unicodedata.normalize('NFKC',name).split()).casefold()


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('w',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


def load_board(root):
    path=Path(root)/BOARD_FILE
    if not path.exists():return {}
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('version')!=VERSION:raise ValueError('Leaderboard version mismatch. Keep versions separate.')
    return data['players']


def top_ten(root):
    return sorted(load_board(root).values(),key=lambda p:(-p['score'],p['achieved_at']))[:10]


def update_board(root,name,score,attempt):
    players=load_board(root);key=identity(name)
    if not key:raise ValueError('Enter a player name.')
    entry=dict(name=' '.join(name.split()),score=int(score),attempt=attempt,
               achieved_at=datetime.now(timezone.utc).isoformat())
    if key not in players or score>players[key]['score']:
        players[key]=entry
    atomic_json(Path(root)/BOARD_FILE,dict(version=VERSION,players=players))
    return top_ten(root)


def score_race(t,values,calibration):
    """Shape/timing score, with no lag search or time warping.

    Remove static level and global amplitude using robust percentiles. Calibration
    still checks that the race contains real movement above the noise floor.
    """
    t=np.asarray(t);values=np.asarray(values)
    if len(t)<950 or t[0]>.04 or t[-1]<19.95 or np.diff(t).max()>.08:
        raise ValueError('Incomplete race data. This attempt cannot receive a leaderboard score.')
    measured=np.interp(GRID,t,values)*calibration['direction']
    lo,hi=np.percentile(measured,[5,95]);span=float(hi-lo)
    expected=target(GRID);expected=(expected-np.percentile(expected,5))/(np.percentile(expected,95)-np.percentile(expected,5))
    if span<max(calibration['amplitude']*.1,calibration['noise']*6,8.):
        normalized=np.zeros_like(measured);correlation=0.;rmse=float(np.sqrt(np.mean(expected**2)));points=0
    else:
        normalized=(measured-lo)/span
        correlation=float(np.corrcoef(expected,normalized)[0,1])
        if not np.isfinite(correlation):correlation=0.
        rmse=float(np.sqrt(np.mean((normalized-expected)**2)))
        points=int(round(1000*max(0.,correlation)*(.6+.4*max(0.,1-rmse))))
    return dict(points=int(np.clip(points,0,1000)),correlation=correlation,normalized_rmse=rmse,
                race_span_adc=span,formula='1000 * max(0, correlation) * (0.6 + 0.4 * max(0, 1 - normalized_RMSE))',
                normalization='Separate 5th/95th-percentile level/range normalization; no fitted lag or time warp')


class Attempt:
    def __init__(self,root,name,mode):
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
        self.id=stamp+'_'+uuid.uuid4().hex[:10]
        self.folder=Path(root)/'attempts'/self.id;self.folder.mkdir(parents=True)
        self.file=(self.folder/'samples.csv').open('w',newline='',encoding='utf-8')
        self.writer=csv.writer(self.file)
        self.writer.writerow(['source_time_s','attempt_time_s','phase','spiro_adc','emg_adc','belt_adc'])
        self.meta=dict(version=VERSION,attempt=self.id,name=name,mode=mode,status='recording',
                       created_at=datetime.now(timezone.utc).isoformat(),nominal_sample_rate=FS,
                       scoring_input='respiratory belt only',phase_events=[],duration_s=DURATION)
        self.first=None
        atomic_json(self.folder/'metadata.json',self.meta)
    def write(self,rows,phase):
        if self.first is None:self.first=rows[0,0]
        self.writer.writerows((float(r[0]),float(r[0]-self.first),phase,float(r[1]),float(r[2]),float(r[3])) for r in rows)
    def phase(self,name,t):
        self.meta['phase_events'].append(dict(phase=name,source_time_s=float(t)))
        self.file.flush()
    def close(self,status,**details):
        if not self.file.closed:
            self.file.flush();os.fsync(self.file.fileno());self.file.close()
        self.meta.update(status=status,**details)
        atomic_json(self.folder/'metadata.json',self.meta)


class Engine:
    """Sensor-time state machine. GUI timing never determines the game score."""
    def __init__(self,root,mode='hardware'):
        self.root=Path(root);self.mode=mode;self.phase='idle';self.phase_start=None
        self.attempt=None;self.pending_name=None;self.last_t=None
        self.sos=signal.butter(3,3,fs=FS,output='sos');self.zi=None
        self.pending=np.empty((0,5));self.rest=[];self.rest_noise=[];self.cal_t=[];self.cal_y=[]
        self.race_t=[];self.race_y=[];self.trace_t=[];self.trace_y=[]
        self.calibration=None;self.events=[];self.last_result=None;self.breath_count=0
        self.calibration_feedback={}
        self.calibration_peaks=[];self.calibration_direction=None
    def start(self,name):
        name=' '.join(name.split())[:50]
        if not name:raise ValueError('Enter a name before starting.')
        if self.attempt:raise ValueError('Finish or cancel the current attempt first.')
        self.pending_name=name;self.last_result=None
    def set_phase(self,phase,t):
        self.phase,self.phase_start=phase,float(t)
        if self.attempt:self.attempt.phase(phase,t)
        self.events.append(dict(type='phase',phase=phase))
    def abort(self,reason):
        self.pending_name=None
        if self.attempt:
            self.attempt.close('aborted',reason=reason,calibration=self.calibration)
            self.attempt=None
        self.phase='idle';self.events.append(dict(type='error',message=reason))
    def push(self,rows):
        """Rows are timestamp seconds, spiro, EMG, belt. Call with ~20 ms packets."""
        rows=np.asarray(rows,dtype=float)
        if not len(rows):return
        if not np.isfinite(rows).all():raise ValueError('Non-finite sensor values.')
        if np.any(np.diff(rows[:,0])<=0) or (self.last_t is not None and rows[0,0]<=self.last_t):
            raise ValueError('Sensor timestamp reset. Reconnect.')
        gaps=np.diff(np.r_[self.last_t,rows[:,0]]) if self.last_t is not None else np.diff(rows[:,0])
        if len(gaps) and gaps.max()>.05:raise ValueError('Sensor data gap. Reconnect; interrupted races are not scored.')
        self.last_t=float(rows[-1,0])
        if self.pending_name:
            self.attempt=Attempt(self.root,self.pending_name,self.mode);self.pending_name=None
            self.rest=[];self.rest_noise=[];self.cal_t=[];self.cal_y=[];self.race_t=[];self.race_y=[];self.calibration=None;self.breath_count=0
            self.calibration_feedback={}
            self.calibration_peaks=[];self.calibration_direction=None
            self.set_phase('rest',rows[0,0])
        if self.zi is None:self.zi=signal.sosfilt_zi(self.sos)*rows[0,3]
        low,self.zi=signal.sosfilt(self.sos,rows[:,3],zi=self.zi)
        if self.attempt:self.attempt.write(rows,self.phase)
        data=np.column_stack([rows,low]);data=np.vstack([self.pending,data])
        n=len(data)//24*24;self.pending=data[n:]
        for block in data[:n].reshape(-1,24,5):
            t,y=float(block[-1,0]),float(block[:,4].mean())
            if self.phase=='rest':
                # Adjacent RAW samples estimate electronic jitter, rather than
                # confusing a slow breath or changing belt baseline with noise.
                delta=np.diff(block[:,3]);delta-=np.median(delta)
                raw_noise=1.4826*np.median(np.abs(delta))/np.sqrt(2)
                self.rest_noise.append(float(raw_noise/np.sqrt(len(block))))
            self.trace_t.append(t);self.trace_y.append(y)
            if len(self.trace_t)>1500:self.trace_t=self.trace_t[-1200:];self.trace_y=self.trace_y[-1200:]
            self.tick(t,y)
    def tick(self,t,y):
        if self.phase=='idle':return
        age=t-self.phase_start
        if self.phase=='rest':
            self.rest.append(y)
            if age>=5:self.set_phase('calibrate',t)
        elif self.phase=='calibrate':
            self.cal_t.append(age);self.cal_y.append(y)
            if age>=2 and len(self.cal_y)>75:
                rest=np.asarray(self.rest);noise=max(1.,float(np.median(self.rest_noise)) if self.rest_noise else 1.)
                center=float(np.median(rest));vals=np.asarray(self.cal_y)
                direction=1 if np.percentile(vals,95)-center>=center-np.percentile(vals,5) else -1
                if self.calibration_direction is not None:direction=self.calibration_direction
                z=ndimage.gaussian_filter1d(vals*direction,3)
                span=float(np.percentile(z,95)-np.percentile(z,5))
                prominence=max(8.,5*noise,.05*span)
                peaks,props=signal.find_peaks(z,prominence=prominence,distance=40,width=15)
                completed=[]
                for p,prom in zip(peaks,props['prominences']):
                    # A completed first breath stays completed even when a later
                    # inspiration raises the CURRENT value. Require a sustained
                    # local return, not one noisy sample or the window's last value.
                    begin=p+13
                    returned=z[begin:]<=z[p]-.70*prom
                    if len(returned)>=8 and np.any(np.convolve(returned.astype(int),np.ones(8,dtype=int),'valid')>=8):
                        completed.append(p)
                for p in completed:
                    stamp=self.cal_t[p]
                    if all(abs(stamp-old)>.4 for old in self.calibration_peaks):
                        self.calibration_peaks.append(stamp)
                        self.calibration_direction=direction
                self.breath_count=min(2,len(self.calibration_peaks))
                self.calibration_feedback=dict(noise_adc=noise,span_adc=span,
                    message='One full breath detected. Finish the next breath out.' if self.breath_count==1 else
                            'Waiting for a clear breath in followed by a breath out.')
                if self.breath_count>=2:
                    base=float(np.percentile(vals*direction,10));amp=float(np.percentile(vals*direction,95)-base)
                    if amp<max(12.,noise*8):
                        self.abort('Belt movement is too small. Adjust the belt and click Calibrate + race to retry.');return
                    if np.mean((vals<5)|(vals>16378))>.02:
                        self.abort('Belt is at an ADC limit. Adjust the belt and click Calibrate + race to retry.');return
                    self.calibration=dict(baseline_adc=base*direction,rest_baseline_adc=center,amplitude=amp,
                                          direction=direction,noise=noise,completed_breaths=2,
                                          detected_peak_times_s=self.calibration_peaks[:2],
                                          detection_method='raw-jitter-local-return-v2')
                    self.set_phase('countdown',t)
            if self.phase=='calibrate' and age>=25:
                self.abort(f'Calibration found {self.breath_count}/2 complete breaths. Breathe fully in and out, check belt placement, then click Calibrate + race to retry.')
        elif self.phase=='countdown':
            if age>=3:
                self.set_phase('race',t);self.race_t=[0.];self.race_y=[y]
        elif self.phase=='race':
            self.race_t.append(age);self.race_y.append(y)
            if age>=DURATION:self.complete()
    def complete(self):
        result=score_race(self.race_t,self.race_y,self.calibration)
        attempt=self.attempt
        normalized=(np.asarray(self.race_y)-self.calibration['baseline_adc'])*self.calibration['direction']/self.calibration['amplitude']
        with (attempt.folder/'race_comparison.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['race_time_s','target_normalized','filtered_belt_adc','calibration_normalized_belt'])
            writer.writerows(zip(self.race_t,target(self.race_t),self.race_y,normalized))
        with (attempt.folder/'target.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['time_s','target_normalized','target_adc'])
            writer.writerows(zip(GRID,target(GRID),self.calibration['baseline_adc']+self.calibration['direction']*self.calibration['amplitude']*target(GRID)))
        attempt.close('complete',calibration=self.calibration,result=result,pattern=PATTERN)
        self.attempt=None;self.phase='idle'
        board=update_board(self.root,attempt.meta['name'],result['points'],attempt.id)
        self.last_result=dict(type='result',name=attempt.meta['name'],score=result['points'],metrics=result,
                              board=board,folder=str(attempt.folder))
        self.events.append(self.last_result)
