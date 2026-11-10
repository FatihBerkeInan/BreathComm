"""TRAINING: grid of live word cards; click one to practise it enlarged."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                             QVBoxLayout, QWidget)

from ..analysis import match_label, match_score
from ..templates import RepeatingSchedule
from .waveform_card import WaveformCard


class TrainingPage(QWidget):
    def __init__(self, st):
        super().__init__()
        self.st = st
        self.focus_word = None
        self.practising = False
        self.paused = False
        self.overview_anchor = 0.0
        self._cols = None

        bar = QHBoxLayout()
        self.hint = QLabel("Click any word to practise it.  GRAY = how to breathe,  GREEN = how you are breathing.")
        self.hint.setProperty("role", "info_key")
        bar.addWidget(self.hint, 1)
        self.b_start = QPushButton("START PRACTICE")
        self.b_start.setProperty("primary", True)
        self.b_pause = QPushButton("PAUSE")
        self.b_restart = QPushButton("RESTART PATTERN")
        self.b_next = QPushButton("NEXT WORD")
        self.b_back = QPushButton("ALL WORDS")
        self.cb_live = QCheckBox("Live signal")
        self.cb_live.setChecked(True)
        self.cb_match = QCheckBox("Match indicator")
        self.cb_match.setChecked(True)
        for w in (self.cb_live, self.cb_match, self.b_start, self.b_pause, self.b_restart,
                  self.b_next, self.b_back):
            w.setFocusPolicy(Qt.NoFocus)
            bar.addWidget(w)
        self.b_start.clicked.connect(self.start_practice)
        self.b_pause.clicked.connect(self.toggle_pause)
        self.b_restart.clicked.connect(self.restart_pattern)
        self.b_next.clicked.connect(self.next_word)
        self.b_back.clicked.connect(self.back_to_grid)

        self.focus_card = WaveformCard(st)
        self.focus_card.emphasis = "active"
        self.focus_card.show_axes = True
        self.focus_card.legend = True
        self.focus_card.header = "PRACTICE"
        self.focus_card.hide()

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        self.cards = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.addLayout(bar)
        lay.addWidget(self.focus_card, 3)
        lay.addWidget(self.grid_host, 2)
        self._lay = lay

        st.templates_changed.connect(self.rebuild)
        st.participant_changed.connect(self.rebuild)
        self.rebuild()

    # ------------------------------------------------------------ layout
    def rebuild(self):
        if list(self.cards) != self.st.cfg.words:
            for c in self.cards.values():
                c.setParent(None)
            self.cards = {}
            for w in self.st.cfg.words:
                c = WaveformCard(self.st, w, clickable=True)
                c.clicked.connect(self.select)
                self.cards[w] = c
            self._cols = None
        self.overview_anchor = self.st.now()
        gap = self.st.cfg.display.practice_gap_s
        for w, c in self.cards.items():
            tpl = self.st.template_for(w)
            c.set_template(tpl, RepeatingSchedule(tpl, self.overview_anchor, gap))
        if self.focus_word:
            self.select(self.focus_word)
        self._apply_mode()

    def _apply_mode(self):
        focus = self.focus_word is not None
        self.focus_card.setVisible(focus)
        self._lay.setStretchFactor(self.grid_host, 1 if focus else 1)
        self._lay.setStretchFactor(self.focus_card, 3)
        for w, c in self.cards.items():
            c.static_preview = focus
            c.show_live = not focus
            c.show_cursor = not focus
            c.emphasis = ("selected" if w == self.focus_word else "dim") if focus else "normal"
            c.badge = ""
        for b in (self.b_start, self.b_pause, self.b_restart, self.b_next, self.b_back):
            b.setEnabled(focus)
        self._relayout(force=True)

    def _relayout(self, force=False):
        n = len(self.cards)
        wide = self.width() >= 1400
        if self.focus_word is None:
            cols = 3 if wide else 2
        else:
            cols = n if (wide and n <= 8) else min(n, 4)
        if cols == self._cols and not force:
            return
        self._cols = cols
        while self.grid.count():
            self.grid.takeAt(0)
        for i, c in enumerate(self.cards.values()):
            self.grid.addWidget(c, i // cols, i % cols)
        rows = (n + cols - 1) // cols
        for r in range(max(rows, self.grid.rowCount())):
            self.grid.setRowStretch(r, 1 if r < rows else 0)
        self.grid_host.setMaximumHeight(16777215 if self.focus_word is None else 150 * rows)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    # ----------------------------------------------------------- actions
    def select(self, word):
        self.focus_word = word
        self.practising = False
        self.paused = False
        self.b_pause.setText("PAUSE")
        tpl = self.st.template_for(word)
        fc = self.focus_card
        fc.word = word
        fc.frozen = None
        fc.set_template(tpl, RepeatingSchedule(tpl, self.overview_anchor, self.st.cfg.display.practice_gap_s))
        fc.footer = f"Template {tpl.template_id}  ·  press START PRACTICE"
        self._apply_mode()

    def start_practice(self):
        if not self.focus_word:
            return
        self.practising = True
        self.restart_pattern()

    def restart_pattern(self):
        if not self.focus_word:
            return
        d = self.st.cfg.display
        tpl = self.st.template_for(self.focus_word)
        anchor = self.st.now() + d.practice_lead_s
        self.focus_card.set_template(tpl, RepeatingSchedule(tpl, anchor, d.practice_gap_s, flat_before=True))
        self.focus_card.frozen = None
        self.paused = False
        self.practising = True
        self.b_pause.setText("PAUSE")

    def toggle_pause(self):
        if not self.focus_word:
            return
        if not self.paused:
            self.paused = True
            self.focus_card.frozen = self.st.frame      # freeze display to inspect the attempt
            self.b_pause.setText("RESUME")
        else:
            self.restart_pattern()                       # timeline moved on: start a fresh repetition

    def next_word(self):
        words = self.st.cfg.words
        i = words.index(self.focus_word) if self.focus_word in words else -1
        was = self.practising
        self.select(words[(i + 1) % len(words)])
        if was:
            self.start_practice()

    def back_to_grid(self):
        self.focus_word = None
        self.practising = False
        self.paused = False
        self.focus_card.frozen = None
        self._apply_mode()

    # -------------------------------------------------------------- tick
    def target_fn(self):
        """Target the simulated participant should follow (None = breathe spontaneously)."""
        if self.focus_word and not self.paused:
            return self.focus_card.schedule
        return None

    def tick(self, now):
        fc = self.focus_card
        live = self.cb_live.isChecked()
        fc.show_live = live
        if self.focus_word is None:
            for c in self.cards.values():
                c.show_live = live
                c.update()
            return
        if self.practising and not self.paused and isinstance(fc.schedule, RepeatingSchedule):
            sch = fc.schedule
            rep = sch.repetition(now)
            fc.footer = (f"Template {sch.template.template_id}  ·  get ready" if rep < 1
                         else f"Template {sch.template.template_id}  ·  repetition {rep}  (practice, not recorded)")
            fc.overlay_sub = ""
            fc.badge = ""
            if self.cb_match.isChecked() and live and rep >= 1:
                fr = self.st.frame
                m = (fr.t >= max(now - 4.0, sch.anchor)) & (fr.t <= now)
                if m.sum() > 20:
                    s = match_score(fr.v[m], sch(fr.t[m]))
                    if s is not None:
                        fc.badge = f"Match {s * 100:.0f}%  ·  {match_label(s)}"
        elif self.paused:
            fc.footer = "PAUSED  ·  showing your last attempt"
        fc.update()
        for c in self.cards.values():
            c.update()
