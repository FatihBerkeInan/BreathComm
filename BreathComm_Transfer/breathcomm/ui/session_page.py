"""DATA / SESSION STATUS: participant, word->template mapping, data source, recording."""
from __future__ import annotations

import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView)

from ..acquisition import list_serial_ports
from ..templates import LIBRARY_BY_ID

SOURCES = [
    ("Simulated – follows the target", "sim", "follow"),
    ("Simulated – spontaneous breathing", "sim", "spontaneous"),
    ("Simulated – keyboard (hold SPACE to inhale)", "sim", "keyboard"),
    ("Serial / USB acquisition hardware", "serial", None),
]


class SessionPage(QWidget):
    def __init__(self, st):
        super().__init__()
        self.st = st

        # ---- participant
        pg = QGroupBox("PARTICIPANT")
        pl = QVBoxLayout(pg)
        row = QHBoxLayout()
        self.ed_pid = QLineEdit(st.participant.pid)
        b_load = QPushButton("LOAD / CREATE")
        b_load.clicked.connect(self.load_participant)
        row.addWidget(QLabel("Participant ID"))
        row.addWidget(self.ed_pid, 1)
        row.addWidget(b_load)
        pl.addLayout(row)
        self.lbl_base = QLabel()
        self.lbl_base.setWordWrap(True)
        pl.addWidget(self.lbl_base)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Word", "Template", "Pattern"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        pl.addWidget(self.table, 1)
        mrow = QHBoxLayout()
        b_rand = QPushButton("RANDOMISE MAPPING")
        b_rand.clicked.connect(self.randomize)
        b_save = QPushButton("SAVE MAPPING")
        b_save.clicked.connect(self.save_mapping)
        mrow.addWidget(b_rand)
        mrow.addWidget(b_save)
        mrow.addStretch(1)
        pl.addLayout(mrow)

        # ---- acquisition
        ag = QGroupBox("DATA SOURCE")
        af = QFormLayout(ag)
        a = st.cfg.acq
        self.cb_src = QComboBox()
        for label, *_ in SOURCES:
            self.cb_src.addItem(label)
        for i, (_, s, m) in enumerate(SOURCES):
            if s == a.source and (m is None or m == a.sim_mode):
                self.cb_src.setCurrentIndex(i)
        self.cb_port = QComboBox()
        self.cb_port.setEditable(True)
        b_ref = QPushButton("REFRESH")
        b_ref.clicked.connect(self.refresh_ports)
        prow = QHBoxLayout()
        prow.addWidget(self.cb_port, 1)
        prow.addWidget(b_ref)
        self.sp_baud = QSpinBox()
        self.sp_baud.setRange(1200, 4000000)
        self.sp_baud.setValue(a.baud)
        self.ed_cols = QLineEdit(a.columns)
        self.cb_sig = QComboBox()
        self.cb_sig.addItem("Volume (device outputs volume)", "volume")
        self.cb_sig.addItem("Flow (integrate to volume here)", "flow")
        self.cb_sig.setCurrentIndex(0 if a.spiro_signal == "volume" else 1)
        self.cb_time = QComboBox()
        self.cb_time.addItem("Device timestamps in seconds", 1.0)
        self.cb_time.addItem("Device timestamps in milliseconds", 0.001)
        self.cb_time.addItem("Device timestamps in microseconds", 1e-6)
        self.cb_time.addItem("Ignore device timestamps (stamp on arrival)", -1.0)
        self.ck_zero = QCheckBox("Auto-zero (keep end-expiratory level at 0)")
        self.ck_zero.setChecked(a.auto_zero)
        self.b_connect = QPushButton("CONNECT")
        self.b_connect.setProperty("primary", True)
        self.b_connect.clicked.connect(self.connect_source)
        self.lbl_src = QLabel()
        self.lbl_src.setWordWrap(True)
        af.addRow("Source", self.cb_src)
        af.addRow("Serial port", prow)
        af.addRow("Baud rate", self.sp_baud)
        af.addRow("Line columns", self.ed_cols)
        af.addRow("Spirometer signal", self.cb_sig)
        af.addRow("Timestamps", self.cb_time)
        af.addRow("", self.ck_zero)
        af.addRow("", self.b_connect)
        af.addRow("Status", self.lbl_src)

        # ---- display
        dg = QGroupBox("DISPLAY")
        df = QFormLayout(dg)
        self.cb_theme = QComboBox()
        self.cb_theme.addItems(["dark", "light"])
        self.cb_theme.setCurrentText(st.cfg.display.theme)
        self.cb_theme.currentTextChanged.connect(self.set_theme)
        self.sp_past = QSpinBox(); self.sp_past.setRange(1, 10); self.sp_past.setValue(int(st.cfg.display.past_s)); self.sp_past.setSuffix(" s")
        self.sp_fut = QSpinBox(); self.sp_fut.setRange(4, 20); self.sp_fut.setValue(int(st.cfg.display.future_s)); self.sp_fut.setSuffix(" s")
        self.sp_past.valueChanged.connect(lambda v: setattr(st.cfg.display, "past_s", float(v)))
        self.sp_fut.valueChanged.connect(lambda v: setattr(st.cfg.display, "future_s", float(v)))
        df.addRow("Theme", self.cb_theme)
        df.addRow("History left of cursor", self.sp_past)
        df.addRow("Upcoming right of cursor", self.sp_fut)

        # ---- recording
        rg = QGroupBox("RECORDING")
        rl = QVBoxLayout(rg)
        self.lbl_rec = QLabel()
        self.lbl_rec.setWordWrap(True)
        self.lbl_rec.setTextInteractionFlags(Qt.TextSelectableByMouse)
        b_open = QPushButton("OPEN DATA FOLDER")
        b_open.clicked.connect(self.open_folder)
        self.lbl_rec.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        rl.addWidget(self.lbl_rec, 1)
        rl.addWidget(b_open)

        grid = QGridLayout(self)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.addWidget(pg, 0, 0, 2, 1)
        grid.addWidget(ag, 0, 1)
        grid.addWidget(dg, 1, 1)
        grid.addWidget(rg, 0, 2, 2, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(2, 2)

        st.participant_changed.connect(self.refresh_participant)
        st.templates_changed.connect(self.refresh_participant)
        self.refresh_ports()
        if a.port:
            self.cb_port.setCurrentText(a.port)
        self.refresh_participant()

    # ------------------------------------------------------ participant
    def refresh_participant(self):
        st = self.st
        b = st.baseline
        u = st.cfg.display.units
        cal = "calibrated" if b.source == "calibrated" else "DEFAULT – run Calibration"
        self.lbl_base.setText(
            f"Baseline ({cal}): amplitude {b.amplitude:.3f} {u}, Ti {b.t_insp:.2f} s, Te {b.t_exp:.2f} s, "
            f"rate {b.rate_bpm:.1f}/min.   Folder: {st.participant.folder}")
        words = st.cfg.words
        self.table.setRowCount(len(words))
        for i, w in enumerate(words):
            self.table.setItem(i, 0, QTableWidgetItem(w))
            cb = QComboBox()
            cb.addItems(st.template_ids)
            cb.setCurrentText(st.participant.mapping[w])
            cb.currentTextChanged.connect(lambda tid, r=i: self._describe(r, tid))
            self.table.setCellWidget(i, 1, cb)
            self._describe(i, st.participant.mapping[w])

    def _describe(self, row, tid):
        self.table.setItem(row, 2, QTableWidgetItem(LIBRARY_BY_ID[tid].description))

    def _table_mapping(self):
        return {self.table.item(i, 0).text(): self.table.cellWidget(i, 1).currentText()
                for i in range(self.table.rowCount())}

    def save_mapping(self):
        m = self._table_mapping()
        if len(set(m.values())) != len(m):
            QMessageBox.warning(self, "Mapping", "Each word needs a different template.")
            return
        if self.st.controller.running:
            QMessageBox.warning(self, "Mapping", "Stop the experiment before changing the mapping.")
            return
        self.st.set_mapping(m)

    def randomize(self):
        if self.st.controller.running:
            QMessageBox.warning(self, "Mapping", "Stop the experiment before changing the mapping.")
            return
        if QMessageBox.question(self, "Randomise mapping",
                                "Assign a new random template to every word for this participant?") == QMessageBox.Yes:
            self.st.randomize_mapping()

    def load_participant(self):
        try:
            self.st.set_participant(self.ed_pid.text())
            self.ed_pid.setText(self.st.participant.pid)
        except RuntimeError as e:
            QMessageBox.warning(self, "Participant", str(e))

    # ----------------------------------------------------------- source
    def refresh_ports(self):
        cur = self.cb_port.currentText()
        self.cb_port.clear()
        for dev, desc in list_serial_ports():
            self.cb_port.addItem(dev, dev)
            self.cb_port.setItemData(self.cb_port.count() - 1, desc, Qt.ToolTipRole)
        if cur:
            self.cb_port.setCurrentText(cur)

    def connect_source(self):
        a = self.st.cfg.acq
        _, a.source, mode = SOURCES[self.cb_src.currentIndex()]
        if mode:
            a.sim_mode = mode
        a.port = self.cb_port.currentText().strip()
        a.baud = self.sp_baud.value()
        a.columns = self.ed_cols.text().strip() or "timestamp,spiro,ecg,emg"
        a.spiro_signal = self.cb_sig.currentData()
        ts = self.cb_time.currentData()
        a.use_host_time = ts < 0
        a.time_scale = 1.0 if ts < 0 else ts
        a.auto_zero = self.ck_zero.isChecked()
        if a.source == "serial" and not a.port:
            QMessageBox.warning(self, "Serial", "Choose a serial port.")
            return
        try:
            self.st.connect_source()
        except RuntimeError as e:
            QMessageBox.warning(self, "Data source", str(e))

    def set_theme(self, name):
        from .theme import THEMES
        self.st.cfg.display.theme = name
        self.st.theme = THEMES[name]
        self.st.theme_changed.emit()

    def open_folder(self):
        f = self.st.recorder.folder if self.st.recorder else self.st.participant.folder
        f.mkdir(parents=True, exist_ok=True)
        os.startfile(str(f)) if hasattr(os, "startfile") else None

    # ------------------------------------------------------------- tick
    def tick(self, now):
        src = self.st.source
        fs = self.st.buffer.fs_est
        if src is None:
            self.lbl_src.setText("Not connected")
        else:
            live = "streaming" if src.is_live() else "NOT streaming"
            extra = f", {src.parse_errors} unparsed lines" if getattr(src, "parse_errors", 0) else ""
            self.lbl_src.setText(f"{src.message} — {live}, {fs or 0:.0f} Hz measured, "
                                 f"{self.st.buffer.total} samples{extra}")
        rec = self.st.recorder
        ctl = self.st.controller
        if rec is None:
            self.lbl_rec.setText("No experiment session yet.\n\nA session folder is created when an experiment "
                                 "starts. Training is never recorded. Calibrations are saved in the "
                                 f"participant folder:\n{self.st.participant.folder}")
        else:
            ev = "\n".join(f"  #{n or '-'}  {e:<16} {t:10.3f}" for n, e, t in rec.recent_events[-12:])
            self.lbl_rec.setText(
                f"Session folder:\n{rec.folder}\n\nExperiment: {ctl.status_text}\n"
                f"Trials saved: {rec.n_trials_saved} / {len(ctl.sequence)}\n"
                f"Last file: {rec.last_trial_file.name if rec.last_trial_file else '-'}\n\nRecent events:\n{ev}")
