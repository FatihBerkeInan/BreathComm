"""Standalone poster engagement game. No word classifier or spirometer required."""
from pathlib import Path
import sys,time,queue,collections,math
import numpy as np
import serial
from serial.tools import list_ports
from PyQt5 import QtCore,QtGui,QtWidgets
from core import Engine,FS,DURATION,target,top_ten

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'


class Worker(QtCore.QThread):
    frame=QtCore.pyqtSignal(object)
    event=QtCore.pyqtSignal(object)
    failed=QtCore.pyqtSignal(str)
    def __init__(self,port,mode):
        super().__init__();self.port,self.mode=port,mode;self.commands=queue.Queue();self.running=True
        self.engine=Engine(DATA/('demo' if mode=='demo' else 'hardware'),mode)
        self.rng=np.random.default_rng();self.index=0
    def demo_packet(self):
        t=np.arange(self.index,self.index+24)/FS;self.index+=24
        e=self.engine;age=t-(e.phase_start if e.phase_start is not None else t[0])
        shape=np.zeros(len(t))
        if e.phase=='calibrate':
            for start in [0.,4.]:
                p=(age-start)/4
                shape+=np.where((p>=0)&(p<=1),np.sin(np.pi*np.clip(p,0,1))**2,0)
        elif e.phase=='race':shape=target(age-.18)*.92
        belt=4200+900*shape+self.rng.normal(0,3,len(t))
        return np.column_stack([t,np.zeros(len(t)),np.zeros(len(t)),belt])
    def run(self):
        device=None;pending=b'';last_packet=time.monotonic();first=None;total=0;ready=False;last_ui=0.
        try:
            if self.mode=='hardware':
                device=serial.Serial(self.port,500000,timeout=.02)
                device.write(b'What is your name?\n')
            while self.running:
                while not self.commands.empty():
                    command,value=self.commands.get_nowait()
                    if command=='start':self.engine.start(value)
                    elif command=='cancel':self.engine.abort('Cancelled by operator.')
                if self.mode=='demo':
                    rows=self.demo_packet();self.msleep(20)
                else:
                    pending+=device.read(max(1,min(device.in_waiting,65536)))
                    lines=pending.split(b'\n');pending=lines.pop()
                    if len(pending)>100000:raise ValueError('Invalid serial stream: missing line endings.')
                    batch=[]
                    for line in lines:
                        if line.startswith(b'#'):
                            if b'ERROR' in line:raise ValueError(line.decode(errors='replace'))
                            continue
                        try:stamp,spiro,emg,belt=map(float,line.strip().split(b','))
                        except ValueError:continue
                        batch.append((stamp/1000,spiro,emg,belt))
                    if not batch:
                        if time.monotonic()-last_packet>3:raise ValueError('No sensor packets. Close other Arduino apps and check the connection.')
                        continue
                    rows=np.asarray(batch);last_packet=time.monotonic()
                if first is None:first=float(rows[0,0])
                total+=len(rows)
                if not ready and rows[-1,0]-first>=2:
                    rate=(total-1)/(rows[-1,0]-first)
                    if abs(rate/FS-1)>.05:raise ValueError(f'Received {rate:.0f} Hz. This game needs the buffered 1200 Hz firmware.')
                    ready=True
                for offset in range(0,len(rows),24):self.engine.push(rows[offset:offset+24])
                while self.engine.events:self.event.emit(self.engine.events.pop(0))
                if time.monotonic()-last_ui>=.05:
                    e=self.engine
                    self.frame.emit(dict(phase=e.phase,age=max(0,e.last_t-e.phase_start) if e.phase_start is not None else 0,
                        ready=ready,breaths=e.breath_count,calibration=e.calibration,
                        calibration_feedback=e.calibration_feedback,
                        live_t=e.trace_t[-500:],live_y=e.trace_y[-500:],race_t=e.race_t[:],race_y=e.race_y[:],
                        latest=float(rows[-1,3]),mode=self.mode,has_result=e.last_result is not None))
                    last_ui=time.monotonic()
        except Exception as exc:
            try:self.engine.abort(str(exc))
            except Exception as saving_error:
                self.failed.emit(f'{exc} | Could not finish saving: {saving_error}');return
            self.failed.emit(str(exc))
        finally:
            if self.engine.attempt:
                try:self.engine.abort('Connection closed before race completion.')
                except Exception as exc:self.failed.emit('Could not finalize the interrupted recording: '+str(exc))
            if device:
                try:device.write(b'Stop\n')
                except serial.SerialException:pass
                device.close()


class RacePlot(QtWidgets.QWidget):
    def __init__(self):
        super().__init__();self.data={};self.setMinimumSize(500,330)
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(),QtGui.QColor('#111e32'))
        rect=QtCore.QRectF(62,38,self.width()-85,self.height()-85)
        phase=self.data.get('phase','idle');cal=self.data.get('calibration')
        race=cal is not None and bool(self.data.get('race_t'))
        if race:
            elapsed=min(DURATION,self.data.get('age',0)) if phase=='race' else DURATION
            lo_t,hi_t=(elapsed-3,elapsed+7) if phase=='race' else (0.,20.)
            base,amp,direction=cal['baseline_adc'],cal['amplitude'],cal['direction']
            floor,ceiling=sorted([base-direction*amp*.18,base+direction*amp*1.25])
            times=np.linspace(lo_t,hi_t,700);reference=base+direction*amp*target(times)
            measured_t=self.data['race_t'];measured_y=self.data['race_y']
        else:
            measured_t=self.data.get('live_t',[]);measured_y=self.data.get('live_y',[])
            end=measured_t[-1] if measured_t else 0
            lo_t,hi_t=end-8,end
            floor,ceiling=(min(measured_y),max(measured_y)) if measured_y else (0.,1000.)
            pad=max(20.,(ceiling-floor)*.15);floor-=pad;ceiling+=pad
        def point(t,y):
            fraction=(y-floor)/(ceiling-floor)
            vertical=rect.top()+fraction*rect.height() if race and direction<0 else rect.bottom()-fraction*rect.height()
            return QtCore.QPointF(rect.left()+(t-lo_t)/(hi_t-lo_t)*rect.width(),vertical)
        p.setFont(QtGui.QFont('Segoe UI',10));p.setPen(QtGui.QColor('#7185a2'))
        for level in np.linspace(floor,ceiling,5):
            y=point(lo_t,level).y();p.drawLine(QtCore.QPointF(rect.left(),y),QtCore.QPointF(rect.right(),y))
            p.drawText(3,int(y+4),f'{level:.0f}')
        for mark in range(math.ceil(lo_t),math.floor(hi_t)+1):
            if mark%2==0:
                x=point(mark,floor).x();p.drawText(int(x-9),int(rect.bottom()+22),f'{mark}s' if race else '')
        p.save();p.setClipRect(rect)
        if race:
            line=QtGui.QPainterPath()
            for i,(t,y) in enumerate(zip(times,reference)):
                if i:line.lineTo(point(t,y))
                else:line.moveTo(point(t,y))
            p.setPen(QtGui.QPen(QtGui.QColor('#b99aff'),4));p.drawPath(line)
        line=QtGui.QPainterPath()
        for i,(t,y) in enumerate(zip(measured_t,measured_y)):
            if i:line.lineTo(point(t,y))
            else:line.moveTo(point(t,y))
        p.setPen(QtGui.QPen(QtGui.QColor('#4cf2c3'),3));p.drawPath(line)
        if race and phase=='race':
            x=point(elapsed,floor).x();p.setPen(QtGui.QPen(QtGui.QColor('#ffffff'),1.5,QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(x,rect.top()),QtCore.QPointF(x,rect.bottom()))
            if measured_y:p.setBrush(QtGui.QColor('#4cf2c3'));p.drawEllipse(point(measured_t[-1],measured_y[-1]),5,5)
        p.restore();p.setPen(QtGui.QColor('#bdcfe5'))
        p.drawText(15,24,'PURPLE: target   |   MINT: your breathing   |   belt ADC')
        p.drawText(65,self.height()-8,'Breathe in as the curve rises. Breathe out as it falls.' if race else 'Your live belt signal appears here during calibration.')


def label(text,style=''):
    w=QtWidgets.QLabel(text);w.setTextFormat(QtCore.Qt.PlainText);w.setStyleSheet(style);return w


class Window(QtWidgets.QWidget):
    def __init__(self):
        super().__init__();self.worker=None;self.ready=False;self.busy=False;self.mode='hardware'
        self.setWindowTitle('BreathComm | Poster breathing challenge');self.resize(1280,830)
        self.setStyleSheet('QWidget { background:#0a1322;color:#e9f2ff;font-family:Segoe UI;font-size:14px; } QLineEdit,QComboBox { background:#1b2b43;border:1px solid #3c5070;border-radius:8px;padding:10px; } QPushButton { background:#7655cb;border:0;border-radius:8px;padding:12px;font-weight:bold; } QPushButton:disabled { background:#243147;color:#73839b; } QProgressBar { border:0;background:#243147;border-radius:5px;height:11px; } QProgressBar::chunk { background:#4cf2c3;border-radius:5px; }')
        root=QtWidgets.QVBoxLayout(self)
        root.addWidget(label('BREATHCOMM  /  THE BREATHING CHALLENGE','font-size:28px;font-weight:800;padding:8px;'))
        root.addWidget(label('20 seconds. Follow the wave. Climb the leaderboard.','font-size:17px;color:#b0c1d9;padding-left:8px;'))
        controls=QtWidgets.QHBoxLayout();root.addLayout(controls)
        self.source=QtWidgets.QComboBox();self.source.addItems(['Arduino belt','Demo (simulated)']);controls.addWidget(self.source)
        self.ports=QtWidgets.QComboBox();self.ports.setEditable(True);self.ports.addItems([p.device for p in list_ports.comports()] or ['COM4']);controls.addWidget(self.ports)
        self.connect_button=QtWidgets.QPushButton('Connect');self.connect_button.clicked.connect(self.connect_source);controls.addWidget(self.connect_button)
        self.name=QtWidgets.QLineEdit();self.name.setPlaceholderText('Player name');self.name.setMaxLength(50);controls.addWidget(self.name,1)
        self.start=QtWidgets.QPushButton('Calibrate + race');self.start.setEnabled(False);self.start.clicked.connect(self.start_race);controls.addWidget(self.start)
        self.cancel=QtWidgets.QPushButton('Cancel');self.cancel.setEnabled(False);self.cancel.clicked.connect(self.cancel_race);controls.addWidget(self.cancel)
        body=QtWidgets.QHBoxLayout();root.addLayout(body,1)
        main=QtWidgets.QVBoxLayout();body.addLayout(main,3)
        self.phase=label('Ready for a challenger','font-size:25px;font-weight:bold;color:#ffffff;padding:12px;');main.addWidget(self.phase)
        self.hint=label('Connect the belt, enter a name, then start. Calibration happens before the 20-second race.','color:#c3d2e6;padding-left:12px;');self.hint.setWordWrap(True);main.addWidget(self.hint)
        self.plot=RacePlot();main.addWidget(self.plot,1)
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,1000);self.progress.setTextVisible(False);main.addWidget(self.progress)
        self.result=label('YOUR SCORE     / 1000','font-size:32px;font-weight:bold;color:#4cf2c3;padding:12px;');self.result.setWordWrap(True);main.addWidget(self.result)
        board=QtWidgets.QVBoxLayout();body.addLayout(board,1)
        board.addWidget(label('TOP 10','font-size:27px;font-weight:bold;color:#ffd483;padding:12px;'))
        self.board_mode=label('LIVE BELT LEADERBOARD','font-size:12px;color:#a1b3cd;padding-left:12px;');board.addWidget(self.board_mode)
        self.board_rows=[]
        for rank in range(1,11):
            row=label(f'{rank:02d}   Waiting for a challenger','padding:11px;background:#132139;border-radius:8px;')
            self.board_rows.append(row);board.addWidget(row)
        board.addStretch(1)
        board.addWidget(label('One best score per name.\nEvery attempt is recorded.','color:#a9bdd8;padding:10px;'))
        self.status=label('Close other Arduino/serial apps before connecting. Use comfortable breaths; cancel whenever you want.','color:#a5bad6;padding:8px;');self.status.setWordWrap(True);root.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();root.addLayout(footer)
        footer.addWidget(label('A poster game, not a health measurement. Timing + shape determine the score.','color:#8097b4;'),1)
        open_data=QtWidgets.QPushButton('Open recordings');open_data.clicked.connect(lambda:QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(DATA))));footer.addWidget(open_data)
        self.name.textChanged.connect(self.update_controls)
        self.source.currentIndexChanged.connect(self.source_changed)
        self.name.returnPressed.connect(self.start_race)
        self.load_board()
    def board_root(self):return DATA/('demo' if self.source.currentIndex()==1 else 'hardware')
    def load_board(self):
        board=top_ten(self.board_root())
        self.board_mode.setText('DEMO ONLY | SIMULATED SCORES' if self.source.currentIndex()==1 else 'LIVE BELT LEADERBOARD')
        for i,row in enumerate(self.board_rows):
            if i<len(board):
                entry=board[i];short=QtGui.QFontMetrics(row.font()).elidedText(entry['name'],QtCore.Qt.ElideRight,135)
                row.setText(f'{i+1:02d}   {short}     {entry["score"]}');row.setToolTip(entry['name'])
            else:row.setText(f'{i+1:02d}   Your name could be here');row.setToolTip('')
    def source_changed(self):
        self.ports.setEnabled(self.source.currentIndex()==0);self.load_board()
    def update_controls(self):
        self.start.setEnabled(bool(self.worker and self.ready and not self.busy and self.name.text().strip()))
        self.cancel.setEnabled(self.busy);self.name.setEnabled(not self.busy)
    def connect_source(self):
        if self.worker:
            self.worker.running=False
            if not self.worker.wait(2500):self.status.setText('Waiting for recording to finish saving...');return
            self.worker=None;self.ready=False;self.busy=False
            self.source.setEnabled(True);self.ports.setEnabled(self.source.currentIndex()==0);self.connect_button.setText('Connect');self.update_controls()
            self.status.setText('Disconnected. Saved scores remain available.');return
        self.mode='demo' if self.source.currentIndex()==1 else 'hardware'
        self.worker=Worker(self.ports.currentText(),self.mode)
        self.worker.frame.connect(self.on_frame);self.worker.event.connect(self.on_event);self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self.on_stopped)
        self.source.setEnabled(False);self.ports.setEnabled(False);self.connect_button.setText('Disconnect')
        self.phase.setText('DEMO: simulated sensor' if self.mode=='demo' else 'Connecting to your belt...')
        self.worker.start()
    def start_race(self):
        if not self.start.isEnabled():return
        self.busy=True;self.update_controls();self.result.setText('YOUR SCORE     / 1000');self.progress.setValue(0)
        self.worker.commands.put(('start',self.name.text()))
    def cancel_race(self):
        if self.worker:self.worker.commands.put(('cancel',None))
    def on_frame(self,data):
        self.ready=data['ready'];self.plot.data=data;self.plot.update();self.update_controls()
        phase,age=data['phase'],data['age'];prefix='DEMO | ' if self.mode=='demo' else ''
        if phase=='rest':
            self.phase.setText(prefix+f'1. Settle in  |  {max(0,5-age):.0f}s')
            self.hint.setText('Keep the belt still and breathe comfortably. We are measuring its resting baseline.')
        elif phase=='calibrate':
            self.phase.setText(prefix+f'2. Two comfortable breaths  |  {data["breaths"]}/2')
            feedback=data.get('calibration_feedback',{}).get('message','')
            self.hint.setText('Breathe in and out twice at a comfortable depth. '+feedback)
        elif phase=='countdown':
            self.phase.setText(prefix+f'3. Get ready  |  {max(1,math.ceil(3-age))}')
            self.hint.setText('The race starts automatically. The target begins with two seconds of flat baseline.')
        elif phase=='race':
            self.phase.setText(prefix+f'FOLLOW THE WAVE  |  {max(0,20-age):04.1f}s left')
            self.hint.setText('Purple is the target. Mint is you. Follow the rising and falling curve at the white playhead.')
            self.progress.setValue(round(min(1,age/20)*1000))
        elif not self.busy and not data.get('has_result',False):
            self.phase.setText(prefix+('Ready for a challenger' if self.ready else 'Warming up the sensor...'))
        self.status.setText(('SIMULATED DATA | ' if self.mode=='demo' else 'LIVE BELT | ')+f'Latest raw value: {data["latest"]:.0f} ADC | recordings saved locally for each attempt')
    def on_event(self,event):
        if event['type']=='result':
            self.busy=False;self.progress.setValue(1000);self.update_controls();self.load_board()
            self.phase.setText('RACE COMPLETE' if self.mode=='hardware' else 'DEMO RACE COMPLETE')
            self.result.setText(f'{event["name"]}:  {event["score"]} / 1000')
            self.hint.setText('Your best score is on the board. Enter the next player’s name, or try again to beat your best.')
        elif event['type']=='error':self.on_error(event['message'])
    def on_error(self,message):
        self.busy=False;self.update_controls();self.phase.setText('Attempt stopped');self.hint.setText(message)
    def on_stopped(self):
        self.ready=False;self.busy=False;self.update_controls()
    def closeEvent(self,event):
        if self.worker:
            self.worker.running=False
            if not self.worker.wait(2500):event.ignore();return
        event.accept()


if __name__=='__main__':
    app=QtWidgets.QApplication(sys.argv[:1])
    DATA.mkdir(parents=True,exist_ok=True)
    lock=QtCore.QLockFile(str(DATA/'poster_game.lock'))
    if not lock.tryLock(100):
        QtWidgets.QMessageBox.information(None,'BreathComm','The poster game is already open. Close that window before starting another.');sys.exit(1)
    window=Window();window.show()
    if '--smoke-test' in sys.argv:QtCore.QTimer.singleShot(700,app.quit)
    sys.exit(app.exec_())
