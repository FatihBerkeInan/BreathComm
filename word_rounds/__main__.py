import argparse
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QApplication, QComboBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QVBoxLayout, QWidget)

from breathcomm.app_state import AppState, Frame
from breathcomm.analysis import detect_breaths
from breathcomm.config import AppConfig
from breathcomm.templates import SingleSchedule, LIBRARY
from breathcomm.ui.theme import stylesheet
from breathcomm.ui.waveform_card import WaveformCard
from .acquisition import make_source, ZeroedFlowProcessor
from .protocol import Recording, sequence
from .inspiration import (InspirationBaseline, detect_inspirations,
                          build_inspiration_template, sensor_template_config, GAP_PAIRS_S)

WORD_PREVIEW_S = 2.0


class Window(QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.st = AppState(cfg)
        self.configure_sensor_templates()
        self.st.cfg.display.units = 'device units'
        self.rec = None
        self.segments = []
        self.active = False
        self.planned = False
        self.last_segment = None
        self.setWindowTitle('BreathComm — Three Word Rounds — Live A4')
        self.setStyleSheet(stylesheet(self.st.theme))
        root = QWidget()
        layout = QVBoxLayout(root)
        form = QFormLayout()
        self.pid = QLineEdit(cfg.participant_id)
        self.source = QComboBox()
        self.source.addItems(['Simulation', 'Serial / USB'])
        self.source.setCurrentIndex(int(cfg.acq.source == 'serial'))
        self.port = QLineEdit(cfg.acq.port)
        self.baud = QLineEdit(str(cfg.acq.baud))
        self.columns = QLineEdit(cfg.acq.columns)
        self.scale = QLineEdit(str(cfg.acq.time_scale))
        self.signal = QComboBox()
        self.signal.addItems(['sensor', 'volume', 'flow'])
        self.signal.setCurrentText(cfg.acq.spiro_signal)
        for label, widget in [('Participant', self.pid), ('Source', self.source),
                ('Serial port', self.port), ('Baud', self.baud),
                ('Device columns', self.columns), ('Timestamp scale to seconds', self.scale),
                ('Spirometer input', self.signal)]:
            form.addRow(label, widget)
        layout.addLayout(form)
        self.settings = [self.pid, self.source, self.port, self.baud, self.columns, self.scale, self.signal]
        self.description = QLabel('1–2–3 → 60 s calibration → 1–2–3 → 8 words, repeated for 3 rounds.\n'
            'Each word has one fixed three-breath pattern. Gray = target. Green = spirometer.')
        layout.addWidget(self.description)
        buttons = QHBoxLayout()
        self.start_button = QPushButton('START SESSION')
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton('STOP AND SAVE')
        self.stop_button.clicked.connect(lambda: self.finish('stopped'))
        self.stop_button.setEnabled(False)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        self.zero_button = QPushButton('ZERO FLOW (keep no airflow for 1 second)')
        self.zero_button.clicked.connect(self.zero_flow)
        buttons.addWidget(self.zero_button)
        layout.addLayout(buttons)
        self.status = QLabel('Ready. Simulation produces synthetic ECG, spirometer, and respiration belt.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.large = WaveformCard(self.st)
        self.large.show_axes = self.large.legend = True
        self.large.emphasis = 'active'
        if cfg.acq.spiro_signal == 'sensor':
            self.st.cfg.display.y_label = 'Inspiratory signal above baseline'
            self.st.cfg.display.units = 'ADC counts'
            self.description.setText('Three inspiration pulses per word. Gray = target; green = measured inspiration.\nPositive = inspiration. Baseline = expiration or hold; these cannot be distinguished.')
        layout.addWidget(self.large, 3)
        self.raw_card = WaveformCard(self.st)
        self.raw_card.show_axes = True
        self.raw_card.show_target = False
        self.raw_card.header = 'RAW SPIROMETER — A4 — ADC COUNTS'
        self.raw_card.y_axis_label = 'Raw ADC counts'
        self.raw_card.past, self.raw_card.future = 10, 0.5
        layout.addWidget(self.raw_card, 2)
        grid = QGridLayout()
        self.cards = {}
        for i, word in enumerate(cfg.words):
            card = WaveformCard(self.st, word)
            card.static_preview = True
            card.show_live = False
            card.set_template(self.st.template_for(word))
            self.cards[word] = card
            grid.addWidget(card, i // 4, i % 4)
        self.previews = QWidget()
        self.previews.setLayout(grid)
        layout.addWidget(self.previews, 2)
        self.setCentralWidget(root)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick_safe)
        self.timer.start(25)

    def add_segment(self, phase, start, duration, **extra):
        seg = dict(phase=phase, start=start, end=start+duration, **extra)
        self.segments.append(seg)
        tpl = extra.get('template')
        self.rec.ranges.append(dict(phase=phase, round=extra.get('round', ''),
            position=extra.get('position', ''), word=extra.get('word', ''),
            template_id=tpl.template_id if tpl else '', start_source_s=start,
            end_source_s=start+duration, start_session_s=start-self.rec.start,
            end_session_s=start+duration-self.rec.start, status='planned'))
        return start+duration

    def start(self, checked=False, connect_only=False):
        try:
            a = self.st.cfg.acq
            a.source = 'serial' if self.source.currentIndex() else 'sim'
            a.port, a.baud = self.port.text().strip(), int(self.baud.text())
            a.columns = ','.join(c.strip().lower() for c in self.columns.text().split(','))
            a.time_scale = float(self.scale.text())
            a.spiro_signal = self.signal.currentText()
            self.zero_button.setText('ZERO FLOW (keep no airflow for 1 second)' if a.spiro_signal == 'flow' else 'CONNECT / RESET BASELINE')
            self.st.cfg.display.y_label = 'Inspiratory signal above baseline' if a.spiro_signal == 'sensor' else 'Relative tidal volume'
            self.st.cfg.display.units = 'ADC counts' if a.spiro_signal == 'sensor' else 'device units'
            if a.baud <= 0 or a.time_scale <= 0:
                raise ValueError('Baud and timestamp scale must be positive.')
            names = set(a.columns.split(','))
            if a.source == 'serial' and (not a.port or not {'timestamp', 'spiro', 'resp_belt'}.issubset(names) or not names.intersection({'ecg', 'emg'})):
                raise ValueError('Serial requires a port, timestamp, spiro, resp_belt, and either emg or ecg. Connect each sensor to its own input.')
            src = self.st.source
            if (not connect_only and src and src.is_live()
                    and getattr(self, '_connected_config', None) == self.connection_config()
                    and getattr(self.st.processor, 'ready', True)):
                self.st.set_participant(self.pid.text())
                self.configure_sensor_templates()
                self.preview = False
                self.start_button.setEnabled(False)
                self.zero_button.setEnabled(False)
                for w in self.settings:
                    w.setEnabled(False)
                self.begin()
                return
            if self.st.source:
                self.st.source.stop()
            self.st.set_participant(self.pid.text())
            self.configure_sensor_templates()
            previous_zero = getattr(self.st.processor, 'flow_zero', None)
            self.st._new_stream_objects()
            self.st.processor = ZeroedFlowProcessor(a.spiro_signal, a.auto_zero,
                                                    a.nominal_fs, previous_zero)
            self.st.source = make_source(a, self.st.buffer, self.st.processor, self.st.clock)
            self.st.source.start()
            self._connected_config = self.connection_config()
            self.preview = connect_only
            self.waiting = True
            self.wait_start = time.perf_counter()
            self.start_button.setEnabled(connect_only)
            self.stop_button.setEnabled(True)
            self.zero_button.setEnabled(connect_only)
            for w in self.settings:
                w.setEnabled(connect_only)
            self.status.setText('Connecting sensors…' if a.spiro_signal != 'flow' else 'Connecting sensors. Keep NO airflow for 1 second to measure the flow zero…')
        except Exception as exc:
            QMessageBox.warning(self, 'Cannot start', str(exc))

    def connection_config(self):
        a = self.st.cfg.acq
        return (a.source, a.port, a.baud, a.columns, a.time_scale, a.spiro_signal, a.device_protocol)

    def configure_sensor_templates(self, result=None):
        if self.st.cfg.acq.spiro_signal != 'sensor':
            return
        self.st.cfg.templates = sensor_template_config(self.st.cfg.templates)
        values = result or self.st.participant.data.get('baseline') or {}
        defaults = InspirationBaseline()
        fields = ('amplitude', 't_insp', 'rate_bpm', 'breath_duration', 'n_breaths', 'inactive_gap_s')
        baseline = InspirationBaseline(**{k: values.get(k, getattr(defaults, k)) for k in fields},
                                       t_exp=0., source='inspiration_only')
        self.st.baseline = baseline
        self.st.templates = {s.template_id: build_inspiration_template(s, baseline, self.st.cfg.templates) for s in LIBRARY}
        self.st.ymax = max(t.peak for t in self.st.templates.values())*1.3
        self.st.ymin = -.15*self.st.ymax

    def begin(self):
        seed = random.SystemRandom().randrange(2**31)
        now = self.st.buffer.latest_time()
        folder = self.st.participant.folder / datetime.now().strftime('session_%Y%m%d_%H%M%S_%f')
        meta = dict(participant=self.st.participant.pid, created=datetime.now().astimezone().isoformat(),
            source=self.st.cfg.acq.source, acquisition=vars(self.st.cfg.acq),
            seed=seed, sequence=sequence(seed), mapping=dict(self.st.participant.mapping),
            units='Source device units; timestamps in seconds', range_convention='start inclusive, end exclusive')
        meta['flow_zero_adc'] = getattr(self.st.processor, 'flow_zero', None)
        meta['calibration_signal'] = self.st.cfg.acq.spiro_signal
        meta['word_preview_s'] = WORD_PREVIEW_S
        meta['template_config'] = vars(self.st.cfg.templates)
        if self.st.cfg.acq.spiro_signal == 'sensor':
            meta['inspiration_gap_pairs_s_before_compression'] = GAP_PAIRS_S
        meta['device_firmware'] = getattr(self.st.source, 'firmware', None)
        if self.st.cfg.acq.spiro_signal == 'sensor':
            meta['sensor_semantics'] = 'inspiration_only; baseline = expiration or hold, not distinguished'
        self.rec = Recording(folder, meta, now)
        self.segments, self.last_segment = [], None
        end = self.add_segment('calibration_countdown', now, 3)
        self.cal_start = end
        self.cal_end = self.add_segment('calibration', end, 60)
        self.index = self.st.buffer.total
        self.active, self.planned, self.waiting = True, False, False
        self.previews.hide()
        self.rec.save_meta('recording')

    def plan_words(self):
        rows = self.st.buffer.range(self.cal_start, self.cal_end)
        sensor = self.st.cfg.acq.spiro_signal == 'sensor'
        result = (detect_inspirations if sensor else detect_breaths)(rows[:, 0], rows[:, 2])
        if result is None:
            raise RuntimeError('Calibration could not detect at least two complete inspiration pulses. Session saved. Check that A4 rises during inspiration and returns to its resting baseline between pulses.')
        if sensor:
            self.configure_sensor_templates(result)
            auxiliary = 'emg' if 'emg' in self.st.cfg.acq.columns.split(',') else 'ecg'
            self.st.participant.save_calibration(rows, result, self.st.baseline.to_dict(),
                columns=['timestamp', 'spiro_raw', 'inspiratory_signal', auxiliary, 'resp_belt'])
            if hasattr(self.st.source, 'baseline_amp'):
                self.st.source.baseline_amp = self.st.baseline.amplitude
        else:
            self.st.accept_calibration(rows, result)
        self.rec.meta['baseline'] = self.st.baseline.to_dict()
        self.rec.meta['calibration_detection'] = result
        self.rec.meta['templates'] = {w: self.st.template_for(w).to_metadata() for w in self.cards}
        end = max(self.cal_end, self.st.now())
        if end > self.cal_end:
            self.add_segment('preparation', self.cal_end, end-self.cal_end)
        for item in self.rec.meta['sequence']:
            if item['position'] == 1:
                end = self.add_segment('round_countdown', end, 3, round=item['round'])
            tpl = self.st.template_for(item['word'])
            end = self.add_segment('word_preview', end, WORD_PREVIEW_S,
                                   template=tpl, target_start=end+WORD_PREVIEW_S, **item)
            end = self.add_segment('word', end, tpl.duration, template=tpl, **item)
            end = self.add_segment('rest', end, 2, round=item['round'])
        for word, card in self.cards.items():
            card.set_template(self.st.template_for(word))
        self.planned = True
        self.previews.show()
        self.rec.save_meta('recording')

    def target(self, ts):
        values = np.full(np.shape(ts), np.nan)
        for s in self.segments:
            if s['phase'] == 'word':
                mask = (ts >= s['start']) & (ts < s['end'])
                values[mask] = s['template'].value(ts[mask]-s['start'])
        return values

    def tick_safe(self):
        try:
            self.tick()
        except Exception as exc:
            self.timer.stop()
            try:
                if self.active:
                    self.finish('error')
            except Exception as save_exc:
                exc = RuntimeError(f'{exc}\nExcel export failed: {save_exc}. CSV remains in {self.rec.folder}')
            QMessageBox.critical(self, 'Session error', str(exc))
            self.timer.start(25)

    def tick(self):
        if getattr(self, 'waiting', False):
            src = self.st.source
            rows = self.st.buffer.last(50)
            if src.is_live() and getattr(src, 'device_ready', True) and len(rows) and np.isfinite(rows[:, [1, 3, 4]]).all() and getattr(self.st.processor, 'ready', True):
                if self.preview:
                    self.waiting = False
                    self.status.setText(f'Connected — {src.message}. Watch the A4 trace respond to breathing, then START SESSION.' + (' Use ZERO FLOW with no airflow first.' if self.st.cfg.acq.spiro_signal == 'flow' else ' Sensor mode uses the measured waveform directly.'))
                else:
                    self.begin()
            elif time.perf_counter()-self.wait_start > 8:
                message = src.message
                if not getattr(src, 'device_ready', True):
                    message += ' — expected buffered Arduino firmware identity was not received'
                self.finish('connection_failed')
                raise RuntimeError(f'Cannot connect sensors: {message}. Check that the Arduino USB cable is connected and the serial port is correct.')
            self.refresh_signals()
            return
        if not self.active:
            if self.st.source and self.st.source.is_live():
                self.refresh_signals()
            return
        src = self.st.source
        if not src.is_live():
            raise RuntimeError(f'Sensor stream stopped. {src.message}')
        if self.st.buffer.total-self.index > self.st.buffer.cap:
            raise RuntimeError('Acquisition buffer overflow. Recording stopped to avoid silent sample loss.')
        rows, new_index = self.st.buffer.since(self.index)
        latest = self.st.buffer.latest_time()
        if not self.planned and latest >= self.cal_end:
            self.plan_words()
        self.rec.write(rows, self.segments)
        self.index = new_index
        self.refresh_signals()
        now = self.st.frame.now
        for r in self.rec.ranges:
            if latest >= r['end_source_s']:
                r['status'] = 'complete'
        current = next((s for s in self.segments if s['start'] <= now < s['end']), None)
        if self.planned:
            src.target_fn = self.target
        if current:
            phase = current['phase']
            word = current.get('word', '')
            self.large.word = word
            self.large.overlay = str(min(3, int(now-current['start'])+1)) if 'countdown' in phase else ''
            self.large.header = f"ROUND {current.get('round', '')}   WORD {current.get('position', '')} / 8" if word else phase.replace('_', ' ').upper()
            self.large.overlay_sub = ('Breathe normally — baseline means expiration or hold' if self.st.cfg.acq.spiro_signal == 'sensor' else 'Breathe normally') if phase == 'calibration' else ''
            tpl = current.get('template')
            target_start = current.get('target_start', current['start'])
            self.large.set_template(tpl, SingleSchedule(tpl, target_start) if tpl else None)
            if phase == 'word_preview':
                self.large.header += f"   PREPARE {max(0, current['end']-now):.1f} s"
            self.status.setText(f"{src.label} — {phase.replace('_', ' ')} — {max(0, current['end']-now):.1f} s remaining\nRecording: {self.rec.folder}")
            for w, card in self.cards.items():
                card.emphasis = 'selected' if w == word else 'normal'
                card.update()
        self.large.update()
        if self.planned and latest >= self.segments[-1]['end']:
            self.finish('complete')

    def finish(self, status):
        self.waiting = False
        path = None
        if self.active:
            self.active = False
            rows, self.index = self.st.buffer.since(self.index)
            self.rec.write(rows, self.segments)
            latest = self.st.buffer.latest_time()
            for r in self.rec.ranges:
                if latest >= r['end_source_s']:
                    r['status'] = 'complete'
                elif latest > r['start_source_s']:
                    r['status'] = 'interrupted'
                    r['end_source_s'] = latest
                    r['end_session_s'] = latest-self.rec.start
                else:
                    r['status'] = 'not_recorded'
            self.rec.meta['last_sample_source_s'] = latest
            self.status.setText('Saving Excel workbook…')
            QApplication.processEvents()
            try:
                path = self.rec.export(status)
            finally:
                self.rec.close()
        # Keep the live preview reading after recording ends. Saving must not
        # depend on USB-reader shutdown, and the next session reuses the stream.
        if self.st.source and status == 'connection_failed':
            self.st.source.stop()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.previews.show()
        self.zero_button.setEnabled(True)
        for w in self.settings:
            w.setEnabled(True)
        self.status.setText(f'{status.upper()} — Excel saved: {path}' if path else status)

    def zero_flow(self):
        if self.active:
            return
        if not self.st.source or not self.st.source.is_live():
            self.start(connect_only=True)
        elif isinstance(self.st.processor, ZeroedFlowProcessor):
            if self.st.cfg.acq.spiro_signal != 'flow':
                self.st.processor.reset()
                self.status.setText('Display baseline reset. Sensor waveform is measured directly; ready to START SESSION.')
                return
            self.st.processor.request_zero()
            self.preview, self.waiting = True, True
            self.wait_start = time.perf_counter()
            self.status.setText('Keep NO airflow for 1 second. Measuring resting flow zero…')

    def refresh_signals(self):
        frame = self.st.update_frame()
        rows = self.st.buffer.range(frame.now-10, frame.now+1)
        def limits(values):
            values = values[np.isfinite(values)]
            if not len(values):
                return -1, 1
            lo, hi = float(values.min()), float(values.max())
            pad = max((hi-lo)*0.15, 1.0)
            return lo-pad, hi+pad
        if not self.planned:
            frame.ymin, frame.ymax = limits(rows[:, 2])
            self.large.past, self.large.future = 10, 0.5
        else:
            self.large.past = self.large.future = None
        self.raw_card.frozen = Frame(frame.now, rows[:, 0], rows[:, 1], *limits(rows[:, 1]))
        self.raw_card.footer = f'Latest: {rows[-1,1]:.0f} ADC' if len(rows) else 'Waiting for samples'
        self.large.update()
        self.raw_card.update()

    def closeEvent(self, event):
        try:
            self.finish('stopped')
        except Exception as exc:
            QMessageBox.critical(self, 'Save failed', f'{exc}\nRaw CSV is retained in the session folder.')
        if self.st.source:
            try:
                self.st.source.stop()
            except RuntimeError:
                # The reader is a daemon; process exit releases its port.
                pass
        event.accept()


def main():
    p = argparse.ArgumentParser(description='60-second calibration and three randomized eight-word rounds')
    p.add_argument('--participant', default='P001')
    p.add_argument('--source', choices=['sim', 'serial'], default='sim')
    p.add_argument('--port', default='')
    p.add_argument('--baud', type=int, default=115200)
    p.add_argument('--sample-rate', type=float, default=500, help='Nominal samples per second per channel')
    p.add_argument('--device-protocol', choices=['csv', 'breathcomm_r4'], default='csv')
    p.add_argument('--columns', default='timestamp,spiro,ecg,resp_belt')
    p.add_argument('--time-scale', type=float, default=1)
    p.add_argument('--signal', choices=['sensor', 'volume', 'flow'], default='sensor')
    p.add_argument('--connect', action='store_true', help='Connect sensors without starting a recording')
    args = p.parse_args()
    if args.sample_rate <= 0:
        p.error('--sample-rate must be positive')
    cfg = AppConfig(participant_id=args.participant)
    cfg.data_root = str(Path(__file__).resolve().parents[1] / 'word_rounds_data')
    for key in ('source', 'port', 'baud', 'columns', 'time_scale'):
        setattr(cfg.acq, key, getattr(args, key))
    cfg.acq.spiro_signal = args.signal
    cfg.acq.nominal_fs = args.sample_rate
    cfg.acq.device_protocol = args.device_protocol
    app = QApplication(sys.argv[:1])
    win = Window(cfg)
    win.resize(1450, 1000)
    win.showMaximized()
    if args.connect:
        QTimer.singleShot(0, lambda: win.start(connect_only=True))
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
