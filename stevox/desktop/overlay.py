"""Floating status pill at the bottom of the screen. Never takes focus; clicks pass through.

States: idle (tiny bar) · loading · listening (live mirrored waveform, timer, hands-free lock)
        · thinking · done (preview of what was pasted) · copied · error
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QCursor, QFont, QFontMetricsF, QGuiApplication, QLinearGradient, QPainter,
                           QPainterPath, QPen)
from PySide6.QtWidgets import QWidget

from . import winutil

MINT = QColor(61, 220, 151)
TEAL = QColor(56, 189, 248)
VIOLET = QColor(150, 120, 255)
RED = QColor(255, 92, 92)
AMBER = QColor(255, 190, 85)
TEXT = QColor(236, 236, 242)
DIM = QColor(150, 150, 165)

W, H = 520, 120     # window (capsule + hint bubble drawn inside, animated)
N_BARS = 26
BOTTOM_PAD = 10


def _lerp(a, b, t):
    return a + (b - a) * t


class Pill(QWidget):
    def __init__(self, level_fn, show_idle=True):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                         Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.resize(W, H)
        self.level_fn = level_fn
        self.show_idle = show_idle
        self.hotkey_label = "Ctrl + Win"
        self.state = "loading"
        self.text = "Loading model"
        self.locked = False
        self.t_state = time.time()
        self.levels = [0.0] * N_BARS
        self.smooth = 0.0
        self.cur_w, self.cur_h, self.alpha = 120.0, 32.0, 0.0
        self.hint_alpha = 0.0
        self.f_main = QFont("Segoe UI", 10); self.f_main.setWeight(QFont.DemiBold)
        self.f_small = QFont("Segoe UI", 9)
        self.f_mono = QFont("Cascadia Mono", 9) if "Cascadia Mono" in QFont().families() else QFont("Consolas", 9)
        self._hide_at = None
        self._styled = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    # ------------------------------------------------------------------ public
    def set_state(self, state: str, text: str = "", hold_s: float | None = None):
        self.state, self.text = state, text
        self.t_state = time.time()
        self._hide_at = time.time() + hold_s if hold_s else None
        if state == "listening":
            self.levels = [0.0] * N_BARS
            self.locked = False
        self._place()
        self.show()
        if not self._styled:
            winutil.make_overlay(int(self.winId()))
            self._styled = True

    def set_locked(self, v: bool):
        self.locked = v

    # ------------------------------------------------------------------ geometry
    def _place(self):
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        g = screen.availableGeometry()
        self.move(g.x() + (g.width() - W) // 2, g.y() + g.height() - H)

    def _target(self):
        s = self.state
        if s == "idle":
            return (54.0, 8.0) if self.show_idle else (54.0, 8.0)
        if s == "listening":
            return (252.0 if self.locked else 220.0, 44.0)
        if s == "thinking":
            return (124.0, 44.0)
        fm = QFontMetricsF(self.f_main)
        return (min(fm.horizontalAdvance(self.text) + 74, W - 20.0), 44.0)

    def _tick(self):
        now = time.time()
        if self._hide_at and now > self._hide_at:
            self._hide_at = None
            self.state = "idle"
            self.t_state = now
        if self.state == "listening":
            lv = float(self.level_fn() or 0.0)
            self.smooth = _lerp(self.smooth, lv, 0.35)
            self.levels = self.levels[1:] + [self.smooth]
        tw, th = self._target()
        k = 0.22
        self.cur_w = _lerp(self.cur_w, tw, k)
        self.cur_h = _lerp(self.cur_h, th, k)
        want_alpha = 0.0 if (self.state == "idle" and not self.show_idle) else 1.0
        self.alpha = _lerp(self.alpha, want_alpha, 0.18)
        want_hint = 1.0 if (self.state == "listening" and not self.locked and now - self.t_state < 2.6) else 0.0
        self.hint_alpha = _lerp(self.hint_alpha, want_hint, 0.15)
        if self.alpha < 0.02 and want_alpha == 0.0:
            if self.isVisible():
                self.hide()
            return
        self.update()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(self.alpha)
        w, h = self.cur_w, self.cur_h
        x0, y0 = (W - w) / 2, H - h - BOTTOM_PAD
        idle = self.state == "idle"
        r = QRectF(x0, y0, w, h)

        # soft shadow
        if not idle:
            for i in range(6, 0, -1):
                sh = QPainterPath()
                sh.addRoundedRect(r.adjusted(-i, -i + 3, i, i + 3), h / 2 + i, h / 2 + i)
                p.fillPath(sh, QColor(0, 0, 0, 10))

        path = QPainterPath()
        path.addRoundedRect(r, h / 2, h / 2)
        g = QLinearGradient(r.topLeft(), r.bottomLeft())
        if idle:
            g.setColorAt(0, QColor(40, 40, 52, 170)); g.setColorAt(1, QColor(22, 22, 30, 170))
        else:
            g.setColorAt(0, QColor(34, 34, 44, 245)); g.setColorAt(1, QColor(16, 16, 22, 245))
        p.fillPath(path, g)
        # top highlight + border
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 40 if not idle else 25), 1))
        p.drawPath(path)
        if idle or h < 30 or w < 90:
            return

        t = time.time() - self.t_state
        cy = y0 + h / 2
        s = self.state
        if s == "listening":
            self._paint_listening(p, x0, y0, w, h, cy, t)
        elif s == "thinking":
            self._paint_thinking(p, x0, w, cy, t)
        else:
            self._paint_message(p, s, x0, y0, w, h, cy, t)
        if self.hint_alpha > 0.02:
            self._paint_hint(p, y0)

    def _paint_listening(self, p, x0, y0, w, h, cy, t):
        # record dot with halo
        a = 0.5 + 0.5 * math.sin(t * 5)
        halo = QColor(RED); halo.setAlphaF(0.18 * a)
        p.setPen(Qt.NoPen); p.setBrush(halo); p.drawEllipse(QPointF(x0 + 21, cy), 9, 9)
        p.setBrush(RED); p.drawEllipse(QPointF(x0 + 21, cy), 4.5, 4.5)
        # mirrored waveform with gradient + edge fade
        right_pad = 70 if self.locked else 50
        bx0, bx1 = x0 + 38, x0 + w - right_pad
        gap = (bx1 - bx0) / N_BARS
        bw = max(2.0, gap * 0.48)
        grad = QLinearGradient(QPointF(bx0, 0), QPointF(bx1, 0))
        grad.setColorAt(0, TEAL); grad.setColorAt(1, MINT)
        for i, lv in enumerate(self.levels):
            edge = min(1.0, (i + 1) / 4, (N_BARS - i) / 4)
            wobble = 0.08 * (1 + math.sin(t * 9 + i * 0.7)) if lv > 0.05 else 0
            bh = 3 + (lv + wobble) * (h - 18) * (0.45 + 0.55 * edge)
            c = grad
            p.setOpacity(self.alpha * (0.35 + 0.65 * edge))
            p.setBrush(c)
            p.drawRoundedRect(QRectF(bx0 + i * gap, cy - bh / 2, bw, bh), bw / 2, bw / 2)
        p.setOpacity(self.alpha)
        # timer
        p.setFont(self.f_mono); p.setPen(DIM)
        secs = int(t)
        tx = x0 + w - right_pad + 6
        p.drawText(QRectF(tx, y0, 40, h), Qt.AlignVCenter | Qt.AlignLeft, f"{secs // 60}:{secs % 60:02d}")
        if self.locked:
            self._lock_icon(p, x0 + w - 20, cy)

    def _paint_thinking(self, p, x0, w, cy, t):
        p.setPen(Qt.NoPen)
        for i in range(3):
            ph = t * 6.5 - i * 0.75
            up = max(0.0, math.sin(ph))
            c = QColor(VIOLET).lighter(100 + int(40 * up)); c.setAlphaF(0.45 + 0.55 * up)
            p.setBrush(c)
            p.drawEllipse(QPointF(x0 + w / 2 - 18 + i * 18, cy - 4 * up), 4.2, 4.2)

    def _paint_message(self, p, s, x0, y0, w, h, cy, t):
        color = {"done": MINT, "copied": AMBER, "error": RED, "loading": VIOLET}.get(s, DIM)
        if s == "loading":
            p.setPen(Qt.NoPen)
            for i in range(3):
                c = QColor(VIOLET); c.setAlphaF(0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * 4 - i * 0.9)))
                p.setBrush(c); p.drawEllipse(QPointF(x0 + 20 + i * 9, cy), 3, 3)
            tx = x0 + 52
        else:
            # badge pops in
            pop = min(1.0, t / 0.18)
            self._badge(p, s, x0 + 23, cy, color, 0.6 + 0.4 * pop)
            tx = x0 + 42
        p.setFont(self.f_main); p.setPen(TEXT)
        fm = QFontMetricsF(self.f_main)
        avail = w - (tx - x0) - 18
        txt = fm.elidedText(self.text, Qt.ElideRight, avail)
        p.drawText(QRectF(tx, y0, avail, h), Qt.AlignVCenter | Qt.AlignLeft, txt)

    def _paint_hint(self, p, y0):
        text = "Space  hands-free     Esc  cancel"
        fm = QFontMetricsF(self.f_small)
        bw = fm.horizontalAdvance(text) + 28
        r = QRectF((W - bw) / 2, y0 - 34, bw, 24)
        p.setOpacity(self.alpha * self.hint_alpha)
        path = QPainterPath(); path.addRoundedRect(r, 12, 12)
        p.fillPath(path, QColor(24, 24, 32, 230))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 30), 1)); p.drawPath(path)
        # keys highlighted
        p.setFont(self.f_small)
        x = r.x() + 14
        for part, col in (("Space", TEXT), ("  hands-free     ", DIM), ("Esc", TEXT), ("  cancel", DIM)):
            p.setPen(col)
            p.drawText(QRectF(x, r.y(), 300, r.height()), Qt.AlignVCenter | Qt.AlignLeft, part)
            x += fm.horizontalAdvance(part)
        p.setOpacity(self.alpha)

    def _badge(self, p, s, cx, cy, color, scale):
        rad = 9 * scale
        p.setPen(Qt.NoPen)
        p.setBrush(color); p.drawEllipse(QPointF(cx, cy), rad, rad)
        pen = QPen(QColor(16, 16, 22), 2.0); pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin); p.setPen(pen)
        k = scale
        if s == "done":
            p.drawPolyline([QPointF(cx - 4 * k, cy), QPointF(cx - 1.2 * k, cy + 3 * k), QPointF(cx + 4.2 * k, cy - 3.2 * k)])
        elif s == "copied":
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(cx - 3 * k, cy - 2 * k, 6 * k, 6 * k), 1, 1)
            p.drawLine(QPointF(cx - 1 * k, cy - 4 * k), QPointF(cx + 4 * k, cy - 4 * k))
        else:
            p.drawLine(QPointF(cx, cy - 4 * k), QPointF(cx, cy + 0.5 * k))
            p.drawPoint(QPointF(cx, cy + 4 * k))
        p.setPen(Qt.NoPen)

    def _lock_icon(self, p, cx, cy):
        p.setPen(QPen(MINT, 1.7)); p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(cx - 3.6, cy - 7.5, 7.2, 8), 0, 180 * 16)
        p.setPen(Qt.NoPen); p.setBrush(MINT)
        p.drawRoundedRect(QRectF(cx - 5.2, cy - 3.2, 10.4, 8.4), 2.2, 2.2)
