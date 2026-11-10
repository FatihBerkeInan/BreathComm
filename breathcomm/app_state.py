"""Shared application state: stream, participant, templates, current frame."""
from __future__ import annotations

import time

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from .acquisition import C_T, C_VOL, RingBuffer, SimulatedSource, SourceClock, SpiroProcessor, make_source
from .experiment import TrialController
from .session import ParticipantStore, SessionRecorder
from .templates import LIBRARY, Baseline, build_template
from .ui.theme import THEMES

FRAME_HISTORY_S = 14.0   # longest past window any view needs


class Frame:
    """Snapshot of the stream for one display refresh, shared by all cards."""
    __slots__ = ("now", "t", "v", "ymin", "ymax")

    def __init__(self, now, t, v, ymin, ymax):
        self.now, self.t, self.v, self.ymin, self.ymax = now, t, v, ymin, ymax


class AppState(QObject):
    templates_changed = pyqtSignal()
    participant_changed = pyqtSignal()
    source_changed = pyqtSignal()
    theme_changed = pyqtSignal()

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.theme = THEMES[cfg.display.theme]
        self.frame = None
        self.source = None
        self.recorder = None
        self._host_origin = time.perf_counter()
        self._new_stream_objects()
        self.template_ids = [s.template_id for s in LIBRARY]
        self.participant = ParticipantStore.load_or_create(
            cfg.data_root, cfg.participant_id, cfg.words, self.template_ids)
        self.baseline = Baseline.from_dict(self.participant.data.get("baseline"))
        self.controller = TrialController(self)
        self.rebuild_templates()

    # ----------------------------------------------------------- stream
    def _new_stream_objects(self):
        a = self.cfg.acq
        self.buffer = RingBuffer(capacity=int(max(a.nominal_fs, 250) * 60 * 20))
        self.clock = SourceClock()
        self.processor = SpiroProcessor(signal_type=a.spiro_signal, auto_zero=a.auto_zero)

    def connect_source(self):
        """(Re)start acquisition with the current cfg.acq. New time base -> new buffer."""
        if self.controller.running:
            raise RuntimeError("Stop the experiment before changing the data source")
        if self.source is not None:
            self.source.stop()
        self._new_stream_objects()
        self.source = make_source(self.cfg.acq, self.buffer, self.processor, self.clock,
                                  baseline_amp=self.baseline.amplitude)
        self.source.start()
        self.source_changed.emit()

    def disconnect_source(self):
        if self.source is not None:
            self.source.stop()
        self.source_changed.emit()

    def set_sim_target(self, fn):
        if isinstance(self.source, SimulatedSource):
            self.source.target_fn = fn

    def now(self):
        n = self.clock.now()
        if n is None:   # no data yet: keep the display moving on host time
            return time.perf_counter() - self._host_origin
        latest = self.buffer.latest_time()
        # never let the cursor run far ahead of real data (e.g. stalled stream)
        return min(n, latest + 0.25) if latest is not None else n

    def update_frame(self):
        now = self.now()
        rows = self.buffer.range(now - FRAME_HISTORY_S, now + 1.0)
        self.frame = Frame(now, rows[:, C_T], rows[:, C_VOL], self.ymin, self.ymax)
        return self.frame

    # ------------------------------------------------------ participant
    def set_participant(self, pid):
        if self.controller.running:
            raise RuntimeError("Stop the experiment before changing participant")
        self.participant = ParticipantStore.load_or_create(
            self.cfg.data_root, pid, self.cfg.words, self.template_ids)
        self.cfg.participant_id = self.participant.pid
        self.baseline = Baseline.from_dict(self.participant.data.get("baseline"))
        self.rebuild_templates()
        self.participant_changed.emit()

    def accept_calibration(self, rows, result):
        self.baseline = Baseline(
            amplitude=result["amplitude"], t_insp=result["t_insp"], t_exp=result["t_exp"],
            rate_bpm=result["rate_bpm"], breath_duration=result["breath_duration"],
            n_breaths=result["n_breaths"], source="calibrated")
        path = self.participant.save_calibration(rows, result, self.baseline.to_dict())
        if isinstance(self.source, SimulatedSource):
            self.source.baseline_amp = self.baseline.amplitude
        self.rebuild_templates()
        self.participant_changed.emit()
        return path

    def set_mapping(self, mapping):
        self.participant.set_mapping(mapping)
        self.templates_changed.emit()

    def randomize_mapping(self):
        self.participant.randomize_mapping(self.cfg.words, self.template_ids)
        self.templates_changed.emit()

    # -------------------------------------------------------- templates
    def rebuild_templates(self):
        self.templates = {s.template_id: build_template(s, self.baseline, self.cfg.templates)
                          for s in LIBRARY}
        peak = max(t.peak for t in self.templates.values())
        # One fixed y-range for every card and both traces; never auto-scaled.
        self.ymax = max(peak * 1.3, self.baseline.amplitude * 2.0)
        self.ymin = -0.15 * self.ymax
        self.templates_changed.emit()

    def template_for(self, word):
        return self.templates[self.participant.mapping[word]]

    # ---------------------------------------------------------- session
    def new_session(self, sequence, exp_cfg):
        mapping = dict(self.participant.mapping)
        meta = {
            "participant_id": self.participant.pid,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": self.cfg.to_dict(),
            "experiment": exp_cfg.__dict__,
            "source": {"kind": getattr(self.source, "kind", None),
                       "message": getattr(self.source, "message", "")},
            "fs_measured": self.buffer.fs_est,
            "mapping": mapping,
            "baseline": self.baseline.to_dict(),
            "templates": {tid: self.templates[tid].to_metadata() for tid in sorted(set(mapping.values()))},
            "n_trials": len(sequence),
        }
        self.recorder = SessionRecorder(self.participant.folder, self.participant.pid, meta)
        self.recorder.write_sequence(sequence)
        self.recorder.start_raw(self.buffer)
        return self.recorder

    def close_session(self):
        if self.recorder is not None:
            self.recorder.flush_raw(self.buffer)
            self.recorder.close()

    # ----------------------------------------------------------- status
    def channel_status(self):
        """{'spiro'|'ecg'|'emg': 'Connected'|'No signal'|'Disconnected'}"""
        live = self.source is not None and self.source.is_live()
        rows = self.buffer.last(int((self.buffer.fs_est or 500) * 0.5)) if live else None
        out = {}
        for name, col in (("spiro", 1), ("ecg", 3), ("emg", 4)):
            if not live:
                out[name] = "Disconnected"
            elif len(rows) and np.isfinite(rows[:, col]).any():
                out[name] = "Connected"
            else:
                out[name] = "No signal"
        return out
