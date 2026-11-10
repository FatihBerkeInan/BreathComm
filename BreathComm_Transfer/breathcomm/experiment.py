"""Experimental trial state machine.

    iti -> countdown -> target -> post -> (save) -> iti -> ... -> done

Driven by tick(now, latest) from the UI timer. All times are on the stream's
timestamp axis, so event markers line up exactly with the recorded samples.
Scheduled events (TARGET_START, BREATH_n_START, ...) are logged with their
scheduled stream time, not the time the UI happened to notice them.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from .acquisition import C_T, C_VOL
from .analysis import match_score
from .templates import SingleSchedule

STATUS_TEXT = {
    "idle": "READY", "countdown": "COUNTDOWN", "target": "RECORDING", "post": "RECORDING",
    "iti": "WAITING", "paused": "PAUSED", "done": "COMPLETE",
}


class TrialController(QObject):
    trial_saved = pyqtSignal(dict)
    finished = pyqtSignal()

    def __init__(self, state):
        super().__init__()
        self.st = state
        self.state = "idle"
        self.sequence = []
        self.index = 0
        self.cur = None
        self.schedule = None
        self.cfg = None
        self.rec = None
        self.pause_requested = False
        self.next_time = None
        self.pending = []
        self.last_score = None

    @property
    def running(self):
        return self.state in ("countdown", "target", "post", "iti", "paused")

    @property
    def in_trial(self):
        return self.state in ("countdown", "target", "post")

    @property
    def status_text(self):
        return STATUS_TEXT[self.state]

    def _log(self, event, t, trial="", info=""):
        if self.rec is not None:
            self.rec.log_event(event, t, trial, info)

    # ---------------------------------------------------------- control
    def start(self, sequence, cfg, recorder, now):
        self.sequence = sequence
        self.cfg = cfg
        self.rec = recorder
        self.index = 0
        self.pause_requested = False
        self.last_score = None
        self._log("EXPERIMENT_START", now, info=f"{len(sequence)} trials")
        self.state = "iti"
        self.next_time = now + 1.5

    def toggle_pause(self, now):
        if self.state == "paused":
            self._log("EXPERIMENT_RESUMED", now)
            self.state = "iti"
            self.next_time = now + 1.5
            self.pause_requested = False
        elif self.state == "iti":
            self._log("EXPERIMENT_PAUSED", now)
            self.state = "paused"
        elif self.in_trial:
            self.pause_requested = not self.pause_requested

    def stop(self, now):
        if self.in_trial:
            self._log("TRIAL_ABORTED", now, self.cur["trial_number"])
        if self.running:
            self._log("EXPERIMENT_STOPPED", now, info=f"{self.index} trials completed")
        self.state = "idle"
        self.schedule = None
        self.cur = None

    # ------------------------------------------------------------- tick
    def tick(self, now, latest):
        if now is None or self.state in ("idle", "done", "paused"):
            return
        if self.state == "iti":
            if now >= self.next_time:
                if self.pause_requested:
                    self.pause_requested = False
                    self._log("EXPERIMENT_PAUSED", now)
                    self.state = "paused"
                else:
                    self._begin_trial(now)
            return
        self._fire_events(now)
        c = self.cur
        if self.state == "countdown" and now >= c["target_start"]:
            self.state = "target"
        if self.state == "target" and now >= c["target_end"]:
            self.state = "post"
        if self.state == "post" and latest is not None and latest >= c["trial_end"]:
            self._finish_trial(now)

    def _fire_events(self, now):
        while self.pending and self.pending[0][0] <= now:
            t, name = self.pending.pop(0)
            self._log(name, t, self.cur["trial_number"])

    def _begin_trial(self, now):
        item = self.sequence[self.index]
        word = item["word"]
        tpl = self.st.template_for(word)
        t0 = now
        ts = t0 + self.cfg.countdown_s
        te = ts + tpl.duration
        tend = te + self.cfg.post_roll_s
        self.cur = {
            "trial_number": item["trial"], "target_word": word, "template_id": tpl.template_id,
            "repetition_number": item["repetition"], "template": tpl,
            "trial_start": t0, "countdown_start": t0, "target_start": ts,
            "target_end": te, "trial_end": tend,
            "wall_start": datetime.now().isoformat(timespec="milliseconds"),
        }
        self.schedule = SingleSchedule(tpl, ts, window=(t0, tend))
        ev = [(t0, "TRIAL_START"), (t0, "COUNTDOWN_START"), (ts, "TARGET_START")]
        ev += [(ts + b.start, f"BREATH_{b.index}_START") for b in tpl.breaths]
        ev += [(te, "TARGET_END")]
        self.pending = sorted(ev, key=lambda e: e[0])
        self.state = "countdown"
        self._fire_events(now)

    def _finish_trial(self, now):
        c = self.cur
        self._fire_events(c["trial_end"])
        tpl = c["template"]
        rows = self.st.buffer.range(c["trial_start"], c["trial_end"])
        t = rows[:, C_T]
        in_target = (t >= c["target_start"]) & (t <= c["target_end"])
        target = np.where(in_target, tpl.value(t - c["target_start"]), 0.0)
        phase = np.where(t < c["target_start"], "countdown", np.where(in_target, "target", "post"))
        score = match_score(rows[in_target, C_VOL], target[in_target])
        self.last_score = score
        meta = {k: v for k, v in c.items() if k != "template"}
        meta.update({
            "wall_end": datetime.now().isoformat(timespec="milliseconds"),
            "fs_nominal": self.st.cfg.acq.nominal_fs if self.st.cfg.acq.source == "sim" else "",
            "fs_measured": round(self.st.buffer.fs_est or 0.0, 3),
            "n_samples": int(len(rows)),
            "match_score": "" if score is None else round(score, 4),
            "feedback_shown": self.cfg.show_feedback,
            "match_indicator_shown": self.cfg.show_match,
        })
        if self.rec is not None:
            self.rec.save_trial(meta, rows, target, phase, tpl.to_metadata(), dict(self.st.participant.mapping))
        self._log("TRIAL_END", c["trial_end"], c["trial_number"])
        self.trial_saved.emit(meta)
        self.index += 1
        if self.index >= len(self.sequence):
            self._log("EXPERIMENT_END", now)
            self.state = "done"
            self.schedule = None
            self.finished.emit()
        else:
            self.state = "iti"
            self.next_time = now + self.cfg.iti_s
