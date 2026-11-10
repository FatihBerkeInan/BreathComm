"""EXPERIMENT: randomised trial sequence, active card, recording."""
from __future__ import annotations

import copy

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox,
                             QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
                             QVBoxLayout, QWidget)

from ..analysis import match_label, match_score
from ..session import generate_sequence
from .waveform_card import WaveformCard


def _info(key):
    k = QLabel(key)
    k.setProperty("role", "info_key")
    v = QLabel("—")
    v.setProperty("role", "info_big")
    return k, v


class ExperimentPage(QWidget):
    def __init__(self, st):
        super().__init__()
        self.st = st
        self.ctl = st.controller
        self.sequence = None
        e = st.cfg.experiment

        # ---- setup
        setup = QGroupBox("EXPERIMENT SETUP")
        g = QGridLayout(setup)
        self.sp_reps = QSpinBox(); self.sp_reps.setRange(1, 100); self.sp_reps.setValue(e.reps_per_word)
        self.cb_order = QComboBox()
        self.cb_order.addItem("Block-randomised (each word once per block)", "block")
        self.cb_order.addItem("Fully shuffled (no back-to-back repeats)", "shuffle")
        self.ed_seed = QLineEdit(); self.ed_seed.setPlaceholderText("random")
        self.sp_count = QSpinBox(); self.sp_count.setRange(1, 10); self.sp_count.setValue(e.countdown_s)
        self.sp_iti = QDoubleSpinBox(); self.sp_iti.setRange(0, 60); self.sp_iti.setValue(e.iti_s); self.sp_iti.setSuffix(" s")
        self.sp_post = QDoubleSpinBox(); self.sp_post.setRange(0, 10); self.sp_post.setValue(e.post_roll_s); self.sp_post.setSuffix(" s")
        self.ck_match = QCheckBox("Show match indicator"); self.ck_match.setChecked(e.show_match)
        self.ck_feedback = QCheckBox("Show live spirometer feedback (green)"); self.ck_feedback.setChecked(e.show_feedback)
        items = [("Repetitions / word", self.sp_reps), ("Order", self.cb_order), ("Seed", self.ed_seed),
                 ("Countdown", self.sp_count), ("Inter-trial wait", self.sp_iti), ("Post-roll", self.sp_post)]
        for i, (lab, w) in enumerate(items):
            g.addWidget(QLabel(lab), 0, 2 * i)
            g.addWidget(w, 0, 2 * i + 1)
        g.addWidget(self.ck_match, 1, 0, 1, 3)
        g.addWidget(self.ck_feedback, 1, 3, 1, 4)
        self.b_gen = QPushButton("GENERATE SEQUENCE")
        self.b_start = QPushButton("START EXPERIMENT"); self.b_start.setProperty("primary", True)
        self.b_pause = QPushButton("PAUSE")
        self.b_stop = QPushButton("STOP"); self.b_stop.setProperty("danger", True)
        btns = QHBoxLayout()
        for b in (self.b_gen, self.b_start, self.b_pause, self.b_stop):
            b.setFocusPolicy(Qt.NoFocus)
            btns.addWidget(b)
        g.addLayout(btns, 1, 7, 1, 5)
        self.lbl_seq = QLabel("No sequence yet.")
        self.lbl_seq.setWordWrap(True)
        self.lbl_seq.setProperty("role", "info_key")
        g.addWidget(self.lbl_seq, 2, 0, 1, 12)
        self.setup = setup

        self.b_gen.clicked.connect(self.generate)
        self.b_start.clicked.connect(self.start)
        self.b_pause.clicked.connect(lambda: self.ctl.toggle_pause(self.st.now()))
        self.b_stop.clicked.connect(self.stop)
        self.ck_match.toggled.connect(self._sync_flags)
        self.ck_feedback.toggled.connect(self._sync_flags)

        # ---- live trial view
        self.card = WaveformCard(st)
        self.card.emphasis = "active"
        self.card.show_axes = True
        self.card.legend = True
        self.card.header = "TARGET WORD"

        info = QGroupBox("TRIAL")
        il = QVBoxLayout(info)
        self.v = {}
        for key in ("Trial", "Repetition", "Target", "Status", "Elapsed time", "Last trial match", "Saved"):
            k, val = _info(key.upper())
            il.addWidget(k)
            il.addWidget(val)
            self.v[key] = val
        il.addStretch(1)
        info.setMinimumWidth(230)
        info.setMaximumWidth(300)

        mid = QHBoxLayout()
        mid.addWidget(self.card, 1)
        mid.addWidget(info)

        self.strip = QHBoxLayout()
        self.strip.setSpacing(8)
        self.small = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.addWidget(setup)
        lay.addLayout(mid, 5)
        lay.addLayout(self.strip, 1)

        self.ctl.finished.connect(self._on_finished)
        st.templates_changed.connect(self._rebuild_strip)
        st.participant_changed.connect(self._rebuild_strip)
        self._rebuild_strip()

    def _rebuild_strip(self):
        for c in self.small.values():
            c.setParent(None)
        self.small = {}
        for w in self.st.cfg.words:
            c = WaveformCard(self.st, w)
            c.static_preview = True
            c.show_live = False
            c.emphasis = "dim"
            c.setMaximumHeight(130)
            self.strip.addWidget(c)
            self.small[w] = c
            c.set_template(self.st.template_for(w))
        self.sequence = None
        self.lbl_seq.setText("No sequence yet.")

    def _exp_cfg(self):
        e = copy.copy(self.st.cfg.experiment)
        e.reps_per_word = self.sp_reps.value()
        e.order = self.cb_order.currentData()
        txt = self.ed_seed.text().strip()
        e.seed = int(txt) if txt.lstrip("-").isdigit() else None
        e.countdown_s = self.sp_count.value()
        e.iti_s = self.sp_iti.value()
        e.post_roll_s = self.sp_post.value()
        e.show_match = self.ck_match.isChecked()
        e.show_feedback = self.ck_feedback.isChecked()
        return e

    def _sync_flags(self):
        if self.ctl.cfg is not None:
            self.ctl.cfg.show_match = self.ck_match.isChecked()
            self.ctl.cfg.show_feedback = self.ck_feedback.isChecked()

    # ----------------------------------------------------------- actions
    def generate(self):
        e = self._exp_cfg()
        if e.seed is None:
            import random
            e.seed = random.SystemRandom().randrange(10 ** 6)
            self.ed_seed.setText(str(e.seed))
        self.sequence = generate_sequence(self.st.cfg.words, e.reps_per_word, e.order, e.seed)
        words = [s["word"] for s in self.sequence]
        preview = ", ".join(words[:24]) + (" …" if len(words) > 24 else "")
        self.lbl_seq.setText(f"Sequence ({len(words)} trials, seed {e.seed}): {preview}")

    def start(self):
        if self.st.source is None or not self.st.source.is_live():
            QMessageBox.warning(self, "No data", "The data source is not streaming. Connect it on the DATA / SESSION tab.")
            return
        if self.st.baseline.source != "calibrated":
            r = QMessageBox.question(self, "Not calibrated",
                                     "No baseline calibration for this participant; default template amplitudes "
                                     "will be used.\n\nStart anyway?")
            if r != QMessageBox.Yes:
                return
        if self.sequence is None:
            self.generate()
        e = self._exp_cfg()
        rec = self.st.new_session(self.sequence, e)
        self.ctl.start(self.sequence, e, rec, self.st.now())
        self.v["Saved"].setText("0")

    def stop(self):
        if not self.ctl.running:
            return
        if QMessageBox.question(self, "Stop experiment", "Stop the experiment? The current trial will be discarded; "
                                "saved trials are kept.") != QMessageBox.Yes:
            return
        self.ctl.stop(self.st.now())
        self.st.close_session()
        self.sequence = None

    def _on_finished(self):
        self.st.close_session()
        self.sequence = None

    def target_fn(self):
        return self.ctl.schedule if self.ctl.in_trial else None

    # -------------------------------------------------------------- tick
    def tick(self, now, visible):
        ctl, card = self.ctl, self.card
        running = ctl.running
        self.setup.setEnabled(True)
        for w in (self.sp_reps, self.cb_order, self.ed_seed, self.sp_count, self.sp_iti, self.sp_post,
                  self.b_gen, self.b_start):
            w.setEnabled(not running)
        self.b_pause.setEnabled(running)
        self.b_stop.setEnabled(running)
        self.b_pause.setText("RESUME" if ctl.state == "paused" else
                             ("PAUSE (after trial)" if ctl.pause_requested else "PAUSE"))
        if not visible:
            return

        show_fb = self.ck_feedback.isChecked()
        card.show_live = show_fb
        card.badge = ""
        card.overlay = card.overlay_sub = ""
        n = len(ctl.sequence) if ctl.sequence else (len(self.sequence) if self.sequence else 0)
        active_word = None

        if ctl.in_trial:
            c = ctl.cur
            active_word = c["target_word"]
            card.word = c["target_word"]
            card.set_template(c["template"], ctl.schedule)
            card.show_target = True
            card.show_cursor = True
            dt = now - c["countdown_start"]
            cd = ctl.cfg.countdown_s
            if dt < cd:
                card.overlay = str(cd - int(dt))
            elif dt < cd + ctl.cfg.go_s:
                card.overlay = "GO"
            if ctl.cfg.show_match and ctl.state in ("target", "post") and show_fb:
                fr = self.st.frame
                m = (fr.t >= c["target_start"]) & (fr.t <= min(now, c["target_end"]))
                if m.sum() > 20:
                    s = match_score(fr.v[m], ctl.schedule(fr.t[m]))
                    if s is not None:
                        card.badge = f"Match {s * 100:.0f}%"
            self.v["Trial"].setText(f"{c['trial_number']} / {n}")
            self.v["Repetition"].setText(f"{c['repetition_number']} / {ctl.cfg.reps_per_word}")
            self.v["Target"].setText(c["target_word"])
            el = max(0.0, now - c["target_start"])
            self.v["Elapsed time"].setText(f"{el:.1f} s" if now >= c["target_start"] else "—")
        else:
            card.word = ""
            card.set_template(None, None)
            card.show_cursor = ctl.state in ("iti", "paused")
            if ctl.state == "iti":
                card.overlay = "Relax"
                card.overlay_sub = f"Breathe normally  ·  next trial in {max(0.0, ctl.next_time - now):.1f} s"
            elif ctl.state == "paused":
                card.overlay = "PAUSED"
                card.overlay_sub = "Press RESUME to continue"
            elif ctl.state == "done":
                card.overlay = "Done"
                card.overlay_sub = "All trials completed — thank you"
            else:
                card.overlay = "Ready"
                card.overlay_sub = "Generate a sequence, then press START EXPERIMENT"
            self.v["Target"].setText("—")
            self.v["Elapsed time"].setText("—")
            done = ctl.index if running or ctl.state == "done" else 0
            self.v["Trial"].setText(f"{done} / {n}" if n else "—")
            self.v["Repetition"].setText("—")
        self.v["Status"].setText(ctl.status_text)
        s = ctl.last_score
        self.v["Last trial match"].setText("—" if s is None else f"{s * 100:.0f}%  {match_label(s)}")
        if self.st.recorder is not None and running:
            self.v["Saved"].setText(str(self.st.recorder.n_trials_saved))

        for w, c in self.small.items():
            c.emphasis = "selected" if w == active_word else "dim"
            c.update()
        card.update()
