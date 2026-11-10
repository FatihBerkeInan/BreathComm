import sys, time, threading, collections
import serial
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from PyQt5 import QtCore, QtGui, QtWidgets

PORT = sys.argv[1] if len(sys.argv) > 1 else 'COM4'
BELT_Y_RANGE = (0.0, 13200.0)
class Viewer(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('BreathComm: Live sensor check')
        self.resize(1000, 760)
        self.samples = collections.deque(maxlen=12000)
        self.lock = threading.Lock()
        self.status = 'Connecting to ' + PORT
        self.running = True
        self.raw_toggle = QtWidgets.QCheckBox('Show raw EMG instead of filtered', self)
        self.raw_toggle.setStyleSheet('color: white')
        self.raw_toggle.move(650, 31)
        self.raw_toggle.toggled.connect(self.update)
        threading.Thread(target=self.read_serial, daemon=True).start()
        timer = QtCore.QTimer(self); timer.timeout.connect(self.update); timer.start(50)
        self.timer = timer
    def read_serial(self):
        while self.running:
            try:
                with serial.Serial(PORT, 500000, timeout=0.25) as s:
                    sos = butter(4, [40, 450], btype='bandpass', fs=1200, output='sos')
                    zi = None
                    pending = b''
                    with self.lock: self.samples.clear()
                    self.status = 'Connected: ' + PORT + ' | Waiting for samples'
                    s.write(b'What is your name?\n')
                    while self.running:
                        pending += s.read(max(1, min(s.in_waiting, 65536)))
                        lines = pending.split(b'\n')
                        pending = lines.pop()
                        batch = []
                        for raw in lines:
                            line = raw.decode('ascii', errors='replace').strip()
                            if not line: continue
                            if line.startswith('#'):
                                if 'ERROR' in line: self.status = 'ARDUINO ERROR: ' + line
                                continue
                            parts = line.split(',')
                            if len(parts) != 4: continue
                            try: t, spiro, emg, belt = map(float, parts)
                            except ValueError: continue
                            if not all(np.isfinite([t, spiro, emg, belt])): continue
                            batch.append((t / 1000.0, belt, emg, spiro))
                        if not batch: continue
                        raw_emg = np.asarray([row[2] for row in batch])
                        if zi is None: zi = sosfilt_zi(sos) * raw_emg[0]
                        filtered, zi = sosfilt(sos, raw_emg, zi=zi)
                        with self.lock:
                            self.samples.extend((*row, float(value)) for row, value in zip(batch, filtered))
                        if 'ERROR' not in self.status: self.status = 'Connected: ' + PORT + ' | Last 5 seconds | ADC counts'
                    try: s.write(b'Stop\n')
                    except serial.SerialException: pass
            except (serial.SerialException, OSError):
                self.status = 'Cannot open ' + PORT + ': close other serial apps. Retrying automatically...'
                time.sleep(2)
    def closeEvent(self, event):
        self.running = False
        event.accept()
    def paintEvent(self, event):
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor('#101923'))
        p.setPen(QtGui.QColor('#ffffff')); p.setFont(QtGui.QFont('Arial', 13))
        p.drawText(20, 26, 'Live sensor check: close this window before starting the experiment')
        p.setFont(QtGui.QFont('Arial', 10)); p.drawText(20, 48, self.status)
        with self.lock: rows = list(self.samples)
        if rows:
            latest = rows[-1][0]
            rows = [r for r in rows if r[0] >= latest - 5]
        colors = ['#4ee5a2', '#ffcb70', '#66baff']
        names = ['Respiratory belt (A0): fixed 0-13200 ADC', 'EMG (A2): ' + ('raw' if self.raw_toggle.isChecked() else '40-450 Hz bandpass'), 'Spirometer (A4)']
        h = (self.height()-85)/3
        for i in range(3):
            rect = QtCore.QRectF(70, 65+i*h, self.width()-90, h-30)
            p.fillRect(rect, QtGui.QColor('#1d2b38'))
            p.setPen(QtGui.QColor(colors[i])); p.drawText(int(rect.left()), int(rect.top()-5), names[i])
            column = 4 if i == 1 and not self.raw_toggle.isChecked() else i+1
            if i == 0:
                lo, hi = BELT_Y_RANGE
            elif len(rows) >= 2:
                vals = [r[column] for r in rows]; lo, hi = min(vals), max(vals)
                pad = max((hi-lo)*0.1, 1); lo -= pad; hi += pad
            else:
                continue
            p.setPen(QtGui.QColor('#aebdc8')); p.drawText(5, int(rect.top()+12), f'{hi:.0f}'); p.drawText(5, int(rect.bottom()), f'{lo:.0f}')
            if len(rows) < 2: continue
            path = QtGui.QPainterPath()
            end = rows[-1][0]
            for j, row in enumerate(rows):
                x = rect.right() - (end-row[0])*rect.width()/5
                y = rect.bottom() - (row[column]-lo)*rect.height()/(hi-lo)
                if j == 0: path.moveTo(x,y)
                else: path.lineTo(x,y)
            p.save()
            p.setClipRect(rect)
            p.setPen(QtGui.QPen(QtGui.QColor(colors[i]), 1)); p.drawPath(path)
            p.restore()
        p.end()

app = QtWidgets.QApplication(sys.argv[:1]); window = Viewer(); window.show(); sys.exit(app.exec_())
