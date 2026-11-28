import os
"""Offline end-to-end checks. Test recordings and scoreboards use temporary folders."""
from pathlib import Path
import tempfile,json,csv
import numpy as np
from core import *


def exercise_engine(root,name='Player',direction=1,flat_race=False,cancel=False):
    engine=Engine(root,'test');engine.start(name)
    rng=np.random.default_rng(1)
    for start in range(0,int(60*FS),24):
        t=np.arange(start,start+24)/FS
        phase=engine.phase;age=t-(engine.phase_start or 0.)
        y=np.zeros(len(t))
        if phase=='calibrate':
            for pulse in [0.,4.]:
                p=(age-pulse)/4
                y+=np.where((p>=0)&(p<=1),np.sin(np.pi*np.clip(p,0,1))**2,0)
        elif phase=='race' and not flat_race:y=target(age)
        rows=np.column_stack([t,100+np.arange(len(t)),np.ones(len(t))*321,4000+direction*900*y+rng.normal(0,1,len(t))])
        engine.push(rows)
        if cancel and engine.phase=='calibrate':engine.abort('Test cancellation.');return engine
        if engine.last_result:return engine
    raise AssertionError('Calibration/race did not complete in 60 simulated seconds')


def run():
    cal=dict(direction=1,amplitude=900,noise=1,baseline_adc=4000)
    perfect=score_race(GRID,4000+900*target(GRID),cal)
    assert perfect['points']==1000,perfect
    assert score_race(GRID,9500+200*target(GRID),cal)['points']==1000
    assert score_race(GRID,np.ones(len(GRID))*4000,cal)['points']==0
    delayed=score_race(GRID,4000+900*target(GRID-1),cal)
    assert delayed['points']<perfect['points']-100,delayed
    try:score_race(GRID[:500],np.ones(500),cal)
    except ValueError:pass
    else:raise AssertionError('Incomplete recording was scored')
    temp_root=Path(os.environ.get('BREATHCOMM_TEST_TMP', tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(prefix='breathcomm_poster_test_',dir=temp_root) as temp:
        root=Path(temp)
        assert root.resolve().is_relative_to(temp_root.resolve())
        e=exercise_engine(root/'real',name='Alex')
        assert e.last_result['score']>900,e.last_result
        folder=Path(e.last_result['folder'])
        meta=json.loads((folder/'metadata.json').read_text())
        assert meta['status']=='complete' and meta['calibration']['completed_breaths']==2
        assert [r['phase'] for r in meta['phase_events']]==['rest','calibrate','countdown','race']
        records=list(csv.DictReader((folder/'samples.csv').open()))
        assert len(records)>30*FS
        comparison=list(csv.DictReader((folder/'race_comparison.csv').open()))
        assert 20<=float(comparison[-1]['race_time_s'])<20.03
        assert len(list(csv.DictReader((folder/'target.csv').open())))==1000
        baseline_name=top_ten(root/'real')[0]['name'];score=top_ten(root/'real')[0]['score']
        update_board(root/'real','  ALEX  ',score-1,'worse')
        assert len(load_board(root/'real'))==1 and top_ten(root/'real')[0]['name']==baseline_name
        update_board(root/'real','alex',1000,'better')
        assert top_ten(root/'real')[0]['score']==1000
        for i in range(15):update_board(root/'real',f'Player {i}',i*10,'test')
        assert len(top_ten(root/'real'))==10
        assert len(load_board(root/'real'))==16
        inverse=exercise_engine(root/'inverse',direction=-1)
        assert inverse.calibration['direction']==-1 and inverse.last_result['score']>900
        flat=exercise_engine(root/'flat',flat_race=True)
        assert flat.last_result['score']==0
        aborted=exercise_engine(root/'cancel',cancel=True)
        assert not (root/'cancel'/BOARD_FILE).exists()
        meta_path=next((root/'cancel/attempts').glob('*/metadata.json'))
        assert json.loads(meta_path.read_text())['status']=='aborted'
        gap=Engine(root/'gap');gap.start('Interrupted')
        gap.push(np.column_stack([np.arange(24)/FS,np.zeros((24,2)),np.ones(24)*4000]))
        try:gap.push(np.array([[.2,0,0,4000]]))
        except ValueError:gap.abort('Data gap')
        else:raise AssertionError('Gap was accepted')
        assert not (root/'gap'/BOARD_FILE).exists()
        # Render the actual interface with synthetic race data and a temporary board.
        import app as ui
        ui.DATA=root/'ui'
        q=ui.QtWidgets.QApplication.instance() or ui.QtWidgets.QApplication([])
        window=ui.Window();window.show()
        window.on_frame(dict(phase='race',age=8.,ready=True,breaths=2,calibration=cal,
            race_t=GRID[GRID<=8].tolist(),race_y=(4000+900*target(GRID[GRID<=8])).tolist(),
            latest=4000,live_t=[],live_y=[],has_result=False))
        q.processEvents()
        window.grab().save(str(temp_root/'breathcomm_poster_game_preview.png'))
        window.on_event(dict(type='result',name='Alex',score=997));q.processEvents()
        assert '997' in window.result.text()
        window.close()
        # Exercise actual four-column serial parsing and Worker state transitions.
        worker=ui.Worker('MOCK','hardware');outputs=[];errors=[]
        worker.failed.connect(errors.append)
        worker.event.connect(lambda event:(outputs.append(event),setattr(worker,'running',False)) if event['type']=='result' else None)
        class FakeSerial:
            def __init__(self,*args,**kwargs):self.index=0;self.in_waiting=65536;self.started=False
            def write(self,data):pass
            def close(self):pass
            def read(self,n):
                t=np.arange(self.index,self.index+24)/FS;self.index+=24
                if self.index>60*FS:raise ValueError('Mock serial race timed out')
                if t[0]>2 and not self.started:worker.commands.put(('start','Serial player'));self.started=True
                engine=worker.engine;age=t-(engine.phase_start if engine.phase_start is not None else t[0]);shape=np.zeros(len(t))
                if engine.phase=='calibrate':
                    for pulse in [0.,4.]:
                        p=(age-pulse)/4
                        shape+=np.where((p>=0)&(p<=1),np.sin(np.pi*np.clip(p,0,1))**2,0)
                elif engine.phase=='race':shape=target(age)
                return ''.join(f'{stamp*1000:.6f},789,456,{belt:.4f}\n' for stamp,belt in zip(t,4000+900*shape)).encode()
        original_serial=ui.serial.Serial;ui.serial.Serial=FakeSerial
        try:worker.run()
        finally:ui.serial.Serial=original_serial
        assert not errors,errors
        assert len(outputs)==1 and outputs[0]['score']>900,outputs
        raw_path=Path(outputs[0]['folder'])/'samples.csv'
        with raw_path.open() as f:
            row=next(csv.DictReader(f))
            assert float(row['spiro_adc'])==789 and float(row['emg_adc'])==456
        print(json.dumps(dict(perfect=perfect['points'],one_second_late=delayed['points'],
            engine_score=e.last_result['score'],inverse_score=inverse.last_result['score'],
            flat_score=flat.last_result['score'],saved_raw_rows=len(records),
            scoring_calibration_storage_leaderboard_and_GUI='PASS'),indent=2))


if __name__=='__main__':run()
