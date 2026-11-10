"""CALIBRATION: record resting breathing and derive the participant baseline."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                             QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from ..acquisition import C_T, C_VOL
from ..analysis import detect_breaths
from .waveform_card import WaveformCard


class CalibrationPage(QWidget):
    def __init__(self, st):
        super().__init__()
        self.st = st
        self.t_start = None
        self.result = None
        self.rows = None
        self._last_live = -1.0

        self.instr = QLabel("Breathe normally for 60 seconds.")
        self.instr.setProperty("role", "instruction")
        self.instr.setAlignment(Qt.AlignCenter)

        self.card = WaveformCard(st, "")
        self.card.emphasis = "active"
        self.card.show_axes = True
        self.card.header = "LIVE SPIROMETER"
        self.card.past = 14.0
        self.card.future = 2.0

        ctrl = QHBoxLayout()
        self.sp_dur = QDoubleSpinBox()
        self.sp_dur.setRange(10, 600)
        self.sp_dur.setValue(st.cfg.calibration.duration_s)
        self.sp_dur.setSuffix(" s")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.lbl_time = QLabel("")
        self.b_start = QPushButton("START CALIBRATION")
        self.b_start.setProperty("primary", True)
        self.b_stop = QPushButton("STOP")
        self.b_accept = QPushButton("ACCEPT BASELINE")
        self.b_zero = QPushButton("ZERO SPIROMETER")
        ctrl.addWidget(QLabel("Duration"))
        ctrl.addWidget(self.sp_dur)
        ctrl.addWidget(self.progress, 1)
        ctrl.addWidget(self.lbl_time)
        for b in (self.b_zero, self.b_start, self.b_stop, self.b_accept):
            b.setFocusPolicy(Qt.NoFocus)
            ctrl.addWidget(b)
        self.b_start.clicked.connect(self.start)
        self.b_stop.clicked.connect(self.stop)
        self.b_accept.clicked.connect(self.accept)
        self.b_zero.clicked.connect(lambda: self.st.processor.zero_now())
        self.b_stop.setEnabled(False)
        self.b_accept.setEnabled(False)

        res = QGroupBox("RESULTS")
        g = QGridLayout(res)
        self.vals = {}
        keys = ["Respiratory rate", "Mean breath amplitude", "Mean breath duration",
                "Mean inspiratory time", "Mean expiratory time", "Breaths detected",
                "Shallow target", "Normal target", "Deep target", "Current baseline"]
        for i, k in enumerate(keys):
            kl = QLabel(k.upper())
            kl.setProperty("role", "info_key")
            vl = QLabel("—")
            vl.setProperty("role", "info_big")
            g.addWidget(kl, (i // 5) * 2, i % 5)
            g.addWidget(vl, (i // 5) * 2 + 1, i % 5)
            self.vals[k] = vl

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.addWidget(self.instr)
        lay.addWidget(self.card, 1)
        lay.addLayout(ctrl)
        lay.addWidget(res)
        st.participant_changed.connect(self._show_baseline)
        self._show_baseline()

    def _show_baseline(self):
        b = self.st.baseline
        u = self.st.cfg.display.units
        self.vals["Current baseline"].setText(
            f"{b.amplitude:.3f} {u} ({'calibrated' if b.source == 'calibrated' else 'default'})")
        self._show_levels(b.amplitude)

    def _show_levels(self, amp):
        lv = self.st.cfg.templates.depth_levels
        u = self.st.cfg.display.units
        for key, name in (("S", "Shallow target"), ("M", "Normal target"), ("D", "Deep target")):
            self.vals[name].setText(f"{lv[key]:.1f}× = {lv[key] * amp:.3f} {u}")

    def start(self):
        if self.st.source is None or not self.st.source.is_live():
            QMessageBox.warning(self, "No data", "The data source is not streaming. Connect it on the DATA / SESSION tab.")
            return
        dur = self.sp_dur.value()
        self.instr.setText(f"Breathe normally for {dur:.0f} seconds.")
        self.t_start = self.st.now()
        self.result = None
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.b_accept.setEnabled(False)
        for k in list(self.vals)[:6]:
            self.vals[k].setText("—")

    def stop(self, finished=False):
        if self.t_start is None:
            return
        end = self.st.now() if not finished else self.t_start + self.sp_dur.value()
        rows = self.st.buffer.range(self.t_start, end)
        self.t_start = None
        self.b_start.setEnabled(True)
        self.b_stop.setEnabled(False)
        res = detect_breaths(rows[:, C_T], rows[:, C_VOL]) if len(rows) else None
        if res is None:
            self.instr.setText("Too few breaths detected — please repeat the calibration.")
            return
        self.rows, self.result = rows, res
        u = self.st.cfg.display.units
        self.vals["Respiratory rate"].setText(f"{res['rate_bpm']:.1f} /min")
        self.vals["Mean breath amplitude"].setText(f"{res['amplitude']:.3f} {u}")
        self.vals["Mean breath duration"].setText(f"{res['breath_duration']:.2f} s")
        self.vals["Mean inspiratory time"].setText(f"{res['t_insp']:.2f} s")
        self.vals["Mean expiratory time"].setText(f"{res['t_exp']:.2f} s")
        self.vals["Breaths detected"].setText(str(res["n_breaths"]))
        self._show_levels(res["amplitude"])
        self.b_accept.setEnabled(True)
        self.instr.setText("Calibration finished. Review and press ACCEPT BASELINE.")

    def accept(self):
        if self.result is None:
            return
        path = self.st.accept_calibration(self.rows, self.result)
        self.b_accept.setEnabled(False)
        self.instr.setText(f"Baseline saved ({path.name}). Templates are now scaled to this participant.")

    def tick(self, now):
        if self.t_start is not None:
            dur = self.sp_dur.value()
            el = now - self.t_start
            self.progress.setValue(int(1000 * min(1.0, el / dur)))
            self.lbl_time.setText(f"{el:4.0f} / {dur:.0f} s")
            if el - self._last_live > 5.0 and el > 12:   # rough running count
                self._last_live = el
                rows = self.st.buffer.range(self.t_start, now)
                r = detect_breaths(rows[:, C_T], rows[:, C_VOL])
                self.vals["Breaths detected"].setText(f"{r['n_breaths'] if r else 0} so far")
            if el >= dur:
                self._last_live = -1.0
                self.stop(finished=True)
        self.card.update()
