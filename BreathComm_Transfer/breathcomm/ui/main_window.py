"""Main window: top navigation, display timer, status bar."""
from __future__ import annotations

import time

from PyQt5.QtCore import QEvent, Qt, QTimer
from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QTabWidget

from ..acquisition import SimulatedSource
from .calibration_page import CalibrationPage
from .experiment_page import ExperimentPage
from .session_page import SessionPage
from .theme import stylesheet
from .training_page import TrainingPage

TABS = ["CALIBRATION", "TRAINING", "EXPERIMENT", "DATA / SESSION STATUS"]


class MainWindow(QMainWindow):
    def __init__(self, st):
        super().__init__()
        self.st = st
        self.setWindowTitle("Respiratory Pattern Communication")
        self.calibration = CalibrationPage(st)
        self.training = TrainingPage(st)
        self.experiment = ExperimentPage(st)
        self.session = SessionPage(st)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        for page, name in zip((self.calibration, self.training, self.experiment, self.session), TABS):
            self.tabs.addTab(page, name)
        self.tabs.setCurrentIndex(1)
        self.setCentralWidget(self.tabs)

        self.sb = {}
        for key in ("Participant", "Mode", "Spirometer", "ECG", "EMG", "Sampling"):
            lab = QLabel()
            self.statusBar().addWidget(lab)
            self.sb[key] = lab
        self.statusBar().setSizeGripEnabled(False)

        st.theme_changed.connect(self.apply_theme)
        self.apply_theme()
        QApplication.instance().installEventFilter(self)

        self._last_slow = 0.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.on_frame)
        self.timer.start(int(1000 / st.cfg.display.fps))

    def apply_theme(self):
        self.setStyleSheet(stylesheet(self.st.theme))
        for w in self.findChildren(QLabel) + [self]:
            w.update()

    # Hold SPACE to inhale in the keyboard-simulated mode.
    def eventFilter(self, obj, e):
        if e.type() in (QEvent.KeyPress, QEvent.KeyRelease) and e.key() == Qt.Key_Space:
            src = self.st.source
            if isinstance(src, SimulatedSource) and src.mode == "keyboard":
                if not e.isAutoRepeat():
                    src.key_down = e.type() == QEvent.KeyPress
                return True
        return super().eventFilter(obj, e)

    def on_frame(self):
        st = self.st
        st.update_frame()
        now = st.frame.now
        ctl = st.controller
        ctl.tick(now, st.buffer.latest_time())

        page = self.tabs.currentWidget()
        # Which target should the simulated participant follow?
        if ctl.running:
            st.set_sim_target(self.experiment.target_fn())
        elif page is self.training:
            st.set_sim_target(self.training.target_fn())
        else:
            st.set_sim_target(None)

        self.experiment.tick(now, page is self.experiment)
        if page is self.training:
            self.training.tick(now)
        elif page is self.calibration:
            self.calibration.tick(now)

        host = time.perf_counter()
        if host - self._last_slow > 0.25:
            self._last_slow = host
            st.buffer.update_fs_estimate()
            if st.recorder is not None and ctl.running:
                st.recorder.flush_raw(st.buffer)
            if page is self.session:
                self.session.tick(now)
            self._update_status(page)

    def _update_status(self, page):
        st = self.st
        mode = TABS[self.tabs.indexOf(page)].title().split(" /")[0]
        if st.controller.running:
            mode = f"Experiment ({st.controller.status_text.lower()})"
        ch = st.channel_status()
        fs = st.buffer.fs_est
        self.sb["Participant"].setText(f"Participant: {st.participant.pid}")
        self.sb["Mode"].setText(f"Mode: {mode}")
        self.sb["Spirometer"].setText(f"Spirometer: {ch['spiro']}")
        self.sb["ECG"].setText(f"ECG: {ch['ecg']}")
        self.sb["EMG"].setText(f"EMG: {ch['emg']}")
        self.sb["Sampling"].setText(f"Sampling: {fs:.0f} Hz" if fs and ch["spiro"] != "Disconnected"
                                    else "Sampling: —")

    def closeEvent(self, e):
        if self.st.controller.running:
            if QMessageBox.question(self, "Quit", "An experiment is running. Stop it and quit?") != QMessageBox.Yes:
                e.ignore()
                return
            self.st.controller.stop(self.st.now())
        self.st.close_session()
        if self.st.source is not None:
            self.st.source.stop()
        e.accept()
