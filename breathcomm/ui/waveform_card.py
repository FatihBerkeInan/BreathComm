"""Word card: word label + gray target + green live spirometer + NOW cursor.

All cards read the same Frame (one snapshot of the stream per refresh) and use
the same time mapping and fixed y-range, so gray and green are always on
identical axes and every card agrees on 'now'.
"""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QSizePolicy, QWidget


def _polygon(x, y):
    """numpy -> QPolygonF without a Python loop (writes into the Qt buffer)."""
    n = len(x)
    poly = QPolygonF(n)
    if n == 0:
        return poly
    try:
        ptr = poly.data()
        ptr.setsize(n * 16)
        arr = np.frombuffer(ptr, dtype=np.float64).reshape(n, 2)
        arr[:, 0] = x
        arr[:, 1] = y
    except Exception:
        poly = QPolygonF([QPointF(a, b) for a, b in zip(x, y)])
    return poly


def _decimate(t, v, n_out):
    """Block-mean down to ~n_out points for drawing (display copy only).

    Blocks are aligned to the newest sample so the trace tip stays at the
    latest data. Qt's stroker is slow on dense, noisy sub-pixel segments.
    """
    k = len(t) // max(n_out, 2)
    if k <= 1:
        return t, v
    head = len(t) % k
    tt = t[head:].reshape(-1, k).mean(axis=1)
    vv = v[head:].reshape(-1, k).mean(axis=1)
    tt[-1], vv[-1] = t[-1], v[-k:].mean()
    return tt, vv


def _runs(mask):
    """(start, stop) index pairs of consecutive True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _qcolor(c, alpha_scale=1.0):
    if isinstance(c, str):
        q = QColor(c)
    else:
        q = QColor(*c)
    q.setAlpha(int(q.alpha() * alpha_scale))
    return q


class WaveformCard(QWidget):
    clicked = pyqtSignal(str)

    def __init__(self, state, word="", parent=None, clickable=False):
        super().__init__(parent)
        self.st = state
        self.word = word
        self.template = None
        self.schedule = None          # callable(ts) -> target values (NaN = none)
        self.emphasis = "normal"      # "active" | "selected" | "normal" | "dim"
        self.show_live = True
        self.show_target = True
        self.show_cursor = True
        self.show_axes = False
        self.static_preview = False   # draw the whole template fitted to the card, no scrolling
        self.legend = False
        self.header = ""
        self.overlay = ""             # big centred text (countdown)
        self.overlay_sub = ""
        self.badge = ""               # top-right pill (match indicator)
        self.footer = ""
        self.frozen = None            # Frame shown while paused
        self.past = None              # override display window (s)
        self.future = None
        self.y_axis_label = None
        self.clickable = clickable
        if clickable:
            self.setCursor(Qt.PointingHandCursor)
        self.setMinimumSize(150, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent, False)

    def set_template(self, template, schedule=None):
        self.template = template
        self.schedule = schedule

    def mousePressEvent(self, e):
        if self.clickable and e.button() == Qt.LeftButton:
            self.clicked.emit(self.word)

    # -------------------------------------------------------------- paint
    def paintEvent(self, _):
        th = self.st.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        active = self.emphasis == "active"
        dim = self.emphasis == "dim"
        fade = 0.45 if dim else 1.0

        r = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        if self.emphasis in ("active", "selected"):
            border, bw = _qcolor(th["accent"]), (3.0 if active else 2.5)
        else:
            border, bw = _qcolor(th["border"]), 1.0
        p.setPen(QPen(border, bw))
        p.setBrush(_qcolor(th["card_active"] if active else th["card"]))
        p.drawRoundedRect(r, 12, 12)

        text_col = _qcolor(th["text"], fade)
        dim_col = _qcolor(th["text_dim"], fade)
        y = r.top() + 8

        if self.header:
            f = QFont(self.font().family())
            f.setPointSizeF(max(8.0, min(13.0, r.height() * 0.022)))
            f.setLetterSpacing(QFont.AbsoluteSpacing, 2)
            p.setFont(f)
            p.setPen(dim_col)
            h = f.pointSizeF() * 2.0
            p.drawText(QRectF(r.left(), y, r.width(), h), Qt.AlignCenter, self.header)
            y += h

        if self.word:
            f = QFont(self.font().family())
            size = r.height() * (0.085 if active else 0.12)
            size = min(size, r.width() / (0.95 * max(len(self.word), 3)))   # long words fit the card
            f.setPointSizeF(max(10.0, min(size, 60.0 if active else 30.0)))
            f.setBold(True)
            f.setLetterSpacing(QFont.AbsoluteSpacing, 1.5)
            p.setFont(f)
            p.setPen(text_col)
            h = f.pointSizeF() * 1.9
            p.drawText(QRectF(r.left(), y, r.width(), h), Qt.AlignCenter, self.word)
            y += h

        if self.legend:
            f = QFont(self.font().family())
            f.setPointSizeF(11)
            p.setFont(f)
            h = 22
            half = r.center().x()
            p.setPen(_qcolor(th["target"]))
            p.drawText(QRectF(r.left(), y, half - r.left() - 14, h), Qt.AlignRight | Qt.AlignVCenter,
                       "━  Target = gray")
            if self.show_live:
                p.setPen(_qcolor(th["live"]))
                p.drawText(QRectF(half + 14, y, r.right() - half, h), Qt.AlignLeft | Qt.AlignVCenter,
                           "━  Actual = green")
            y += h

        left = 62 if self.show_axes else 12
        bottom = 30 if self.show_axes else 10
        plot = QRectF(r.left() + left, y + 6, r.width() - left - 14, r.bottom() - bottom - (y + 6))
        if plot.height() > 10 and plot.width() > 10:
            self._draw_plot(p, plot, th, fade)

        if self.badge:
            f = QFont(self.font().family())
            f.setPointSizeF(12 if active else 9)
            f.setBold(True)
            p.setFont(f)
            w = p.fontMetrics().horizontalAdvance(self.badge) + 22
            h = p.fontMetrics().height() + 10
            br = QRectF(r.right() - w - 12, r.top() + 12, w, h)
            p.setPen(Qt.NoPen)
            p.setBrush(_qcolor(th["live"], 0.18))
            p.drawRoundedRect(br, h / 2, h / 2)
            p.setPen(_qcolor(th["live"]))
            p.drawText(br, Qt.AlignCenter, self.badge)

        if self.footer:
            f = QFont(self.font().family())
            f.setPointSizeF(10)
            p.setFont(f)
            p.setPen(dim_col)
            p.drawText(QRectF(r.left() + 14, r.top() + 12, r.width() * 0.4, 20), Qt.AlignLeft, self.footer)

        if self.overlay:
            f = QFont(self.font().family())
            f.setPointSizeF(max(20.0, plot.height() * 0.32))
            f.setBold(True)
            p.setFont(f)
            p.setPen(_qcolor(th["text"], 0.6))
            p.drawText(plot, Qt.AlignCenter, self.overlay)
        if self.overlay_sub:
            f = QFont(self.font().family())
            f.setPointSizeF(max(11.0, plot.height() * 0.05))
            p.setFont(f)
            p.setPen(dim_col)
            sub = QRectF(plot.left(), plot.center().y() + plot.height() * 0.22, plot.width(), plot.height() * 0.2)
            p.drawText(sub, Qt.AlignHCenter | Qt.AlignTop, self.overlay_sub)
        p.end()

    def _draw_plot(self, p, plot, th, fade):
        frame = self.frozen or self.st.frame
        if frame is None:
            return
        ymin, ymax = frame.ymin, frame.ymax
        H, B = plot.height(), plot.bottom()

        def ymap(v):
            return B - (v - ymin) / (ymax - ymin) * H

        grid = _qcolor(th["grid"])
        p.setPen(QPen(grid, 1))
        p.drawLine(QPointF(plot.left(), ymap(0)), QPointF(plot.right(), ymap(0)))

        tgt_pen = QPen(_qcolor(th["target"], fade), 3.0 if self.emphasis == "active" else 2.4)
        tgt_pen.setCapStyle(Qt.RoundCap)
        tgt_pen.setJoinStyle(Qt.RoundJoin)

        if self.static_preview:
            if self.template is not None and self.show_target:
                tpl = self.template
                tt = np.linspace(-0.4, tpl.duration + 0.2, max(60, int(plot.width() / 2)))
                xs = plot.left() + (tt - tt[0]) / (tt[-1] - tt[0]) * plot.width()
                p.setPen(tgt_pen)
                p.drawPolyline(_polygon(xs, ymap(tpl.value(tt))))
            return

        past = self.past if self.past is not None else self.st.cfg.display.past_s
        fut = self.future if self.future is not None else self.st.cfg.display.future_s
        now = frame.now
        t0, span = now - past, past + fut
        W, L = plot.width(), plot.left()

        def xmap(t):
            return L + (t - t0) / span * W

        if self.show_axes:
            f = QFont(self.font().family())
            f.setPointSizeF(9)
            p.setFont(f)
            dim = _qcolor(th["text_dim"], fade)
            for k in range(int(np.ceil(-past / 2)), int(np.floor(fut / 2)) + 1):
                x = xmap(now + 2 * k)
                p.setPen(QPen(grid, 1))
                p.drawLine(QPointF(x, plot.top()), QPointF(x, B))
                p.setPen(dim)
                lab = "0" if k == 0 else f"{2 * k:+d} s"
                p.drawText(QRectF(min(x - 30, plot.right() - 50), B + 4, 60, 16), Qt.AlignCenter, lab)
            step = _nice_step((ymax - ymin) / 4)
            v = np.ceil(ymin / step) * step
            while v <= ymax:
                yy = ymap(v)
                p.setPen(QPen(grid, 1))
                p.drawLine(QPointF(L, yy), QPointF(plot.right(), yy))
                p.setPen(dim)
                p.drawText(QRectF(L - 44, yy - 8, 38, 16), Qt.AlignRight | Qt.AlignVCenter, f"{round(v, 6) + 0.0:g}")
                v += step
            p.save()
            p.translate(plot.left() - 50, plot.center().y())
            p.rotate(-90)
            d = self.st.cfg.display
            p.drawText(QRectF(-H / 2, -10, H, 16), Qt.AlignCenter, self.y_axis_label or f"{d.y_label} ({d.units})")
            p.restore()

        p.save()
        p.setClipRect(plot.adjusted(-2, -4, 2, 4))

        # gray target (upcoming part to the right of the cursor)
        if self.schedule is not None and self.show_target:
            ts = np.linspace(t0, now + fut, max(80, int(W / 3)))
            g = np.asarray(self.schedule(ts), float)
            p.setPen(tgt_pen)
            xs, ys = xmap(ts), ymap(g)
            for a, b in _runs(np.isfinite(g)):
                if b - a > 1:
                    p.drawPolyline(_polygon(xs[a:b], ys[a:b]))

        # green measured signal (real magnitude, same axes)
        if self.show_live and len(frame.t):
            m = (frame.t >= t0) & (frame.t <= now) & np.isfinite(frame.v)
            if m.sum() > 1:
                t, v = _decimate(frame.t[m], frame.v[m], int(W / 3))
                pen = QPen(_qcolor(th["live"], fade), 3.2 if self.emphasis == "active" else 2.6)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                p.drawPolyline(_polygon(xmap(t), ymap(v)))

        # NOW cursor
        if self.show_cursor:
            x = xmap(now)
            p.setPen(QPen(_qcolor(th["cursor"], fade), 1.5))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, B))
            if self.emphasis == "active":
                f = QFont(self.font().family())
                f.setPointSizeF(9)
                f.setBold(True)
                p.setFont(f)
                p.drawText(QRectF(x - 30, plot.top() - 2, 60, 16), Qt.AlignCenter, "NOW")
        p.restore()


def _nice_step(raw):
    if raw <= 0:
        return 1.0
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag
