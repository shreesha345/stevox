"""Shared look: palette, stylesheet, and small custom widgets (toggle switch, keycaps, cards)."""
from __future__ import annotations

import ctypes

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractButton, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

BG = "#0f0f14"
SURFACE = "#16161d"
SURFACE2 = "#1d1d26"
BORDER = "#272733"
TEXT = "#ececf2"
MUTED = "#8c8c9e"
MINT = "#3ddc97"
MINT_DK = "#2fb47c"
VIOLET = "#9678ff"
RED = "#ff5c5c"
AMBER = "#ffbe55"

QSS = f"""
* {{ font-family: 'Segoe UI Variable Text', 'Segoe UI'; font-size: 10pt; color: {TEXT}; }}
QWidget#root, QStackedWidget, QWidget#page {{ background: {BG}; }}
QWidget#sidebar {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
QPushButton#nav {{ text-align: left; padding: 9px 14px; border: none; border-radius: 9px;
                   color: {MUTED}; background: transparent; font-size: 10.5pt; }}
QPushButton#nav:hover {{ background: {SURFACE2}; color: {TEXT}; }}
QPushButton#nav:checked {{ background: #1f2a26; color: {MINT}; font-weight: 600; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QLabel#h1 {{ font-size: 20pt; font-weight: 600; }}
QLabel#h2 {{ font-size: 12.5pt; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#small {{ color: {MUTED}; font-size: 9pt; }}
QLabel#stat {{ font-size: 20pt; font-weight: 600; }}
QLabel#pill {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 9px; padding: 2px 8px;
               color: {MUTED}; font-size: 8.5pt; }}
QLineEdit, QPlainTextEdit, QComboBox {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 10px;
                                        padding: 8px 10px; selection-background-color: #2b5a46; }}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border-color: {MINT_DK}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ background: {SURFACE2}; border: 1px solid {BORDER}; selection-background-color: #24332d; }}
QPushButton {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 9px; padding: 7px 14px; }}
QPushButton:hover {{ background: #252531; }}
QPushButton#primary {{ background: {MINT}; border-color: {MINT}; color: #07140e; font-weight: 600; }}
QPushButton#primary:hover {{ background: #4fe6a4; }}
QPushButton#ghost {{ background: transparent; border: none; color: {MUTED}; padding: 4px 8px; }}
QPushButton#ghost:hover {{ color: {TEXT}; background: {SURFACE2}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2c2c3a; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: {SURFACE2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER}; padding: 6px; border-radius: 10px; }}
QMenu::item {{ padding: 7px 22px 7px 14px; border-radius: 6px; }}
QMenu::item:selected {{ background: {SURFACE2}; }}
QMenu::item:disabled {{ color: {MUTED}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 8px; }}
"""


def dark_titlebar(widget: QWidget):
    """Windows 10/11 dark title bar (DWMWA_USE_IMMERSIVE_DARK_MODE = 20)."""
    try:
        hwnd = int(widget.winId())
        val = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        # Windows 11 caption colour to match the background
        color = ctypes.c_int(0x00140F0F)  # COLORREF 0x00BBGGRR -> #0f0f14
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(color), ctypes.sizeof(color))
    except Exception:
        pass


def card(parent=None) -> QFrame:
    f = QFrame(parent)
    f.setObjectName("card")
    return f


def label(text: str, kind: str | None = None, wrap=False) -> QLabel:
    l = QLabel(text)
    if kind:
        l.setObjectName(kind)
    l.setWordWrap(wrap)
    return l


class Toggle(QAbstractButton):
    """iOS-style switch."""

    def __init__(self, checked=False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self._pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"pos", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def sizeHint(self):
        return QSize(40, 22)

    def _animate(self, on):
        self._anim.stop()
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def _get(self):
        return self._pos

    def _set(self, v):
        self._pos = v
        self.update()

    pos = Property(float, _get, _set)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(1, 1, self.width() - 2, self.height() - 2)
        off, on = QColor("#33333f"), QColor(MINT)
        c = QColor(int(off.red() + (on.red() - off.red()) * self._pos),
                   int(off.green() + (on.green() - off.green()) * self._pos),
                   int(off.blue() + (on.blue() - off.blue()) * self._pos))
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = r.height() - 6
        x = r.x() + 3 + (r.width() - d - 6) * self._pos
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(x, r.y() + 3, d, d))


KEY_LABELS = {"ctrl": "Ctrl", "windows": "Win", "alt": "Alt", "shift": "Shift", "space": "Space",
              "right ctrl": "Right Ctrl", "esc": "Esc"}


class Keycaps(QWidget):
    """Draws a hotkey such as ctrl+windows as keyboard keys."""

    def __init__(self, combo: str = "", size=11, parent=None):
        super().__init__(parent)
        self.size = size
        self.set_combo(combo)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_combo(self, combo: str):
        self.keys = [KEY_LABELS.get(k.strip(), k.strip().upper() if len(k.strip()) <= 3 else k.strip().title())
                     for k in combo.split("+") if k.strip()]
        f = QFont("Segoe UI", self.size)
        f.setWeight(QFont.DemiBold)
        self.font_ = f
        from PySide6.QtGui import QFontMetrics
        fm = QFontMetrics(f)
        self.widths = [max(fm.horizontalAdvance(k) + 22, int(self.size * 3.2)) for k in self.keys]
        self.h = int(self.size * 3.0)
        self.setFixedSize(sum(self.widths) + 22 * max(0, len(self.keys) - 1) + 2, self.h + 4)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(self.font_)
        x = 1
        for i, (k, w) in enumerate(zip(self.keys, self.widths)):
            base = QRectF(x, 3, w, self.h)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#0a0a0e"))
            p.drawRoundedRect(base, 8, 8)
            top = QRectF(x, 0, w, self.h)
            p.setBrush(QColor("#24242f"))
            p.setPen(QPen(QColor("#363645"), 1))
            p.drawRoundedRect(top.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
            p.setPen(QColor(TEXT))
            p.drawText(top, Qt.AlignCenter, k)
            x += w
            if i < len(self.keys) - 1:
                p.setPen(QColor(MUTED))
                p.drawText(QRectF(x, 0, 22, self.h), Qt.AlignCenter, "+")
                x += 22


class LevelMeter(QWidget):
    """Horizontal mic level meter (segments)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.level = 0.0
        self.setFixedHeight(10)
        self.setMinimumWidth(160)

    def set_level(self, v: float):
        self.level = self.level * 0.6 + v * 0.4
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = 28
        gap = 3
        w = (self.width() - gap * (n - 1)) / n
        lit = int(round(self.level * n))
        for i in range(n):
            c = QColor(MINT if i < n * 0.7 else (AMBER if i < n * 0.9 else RED))
            if i >= lit:
                c = QColor("#2a2a36")
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(i * (w + gap), 0, w, self.height()), 2, 2)


_QT_TO_NAME = {Qt.Key_Control: "ctrl", Qt.Key_Meta: "windows", Qt.Key_Alt: "alt", Qt.Key_Shift: "shift",
               Qt.Key_Space: "space", Qt.Key_Super_L: "windows", Qt.Key_Super_R: "windows"}


class HotkeyRecorder(QPushButton):
    """Click, then press the key combination you want. Shown as keycaps."""
    changed = Signal(str)

    def __init__(self, combo: str, parent=None):
        super().__init__(parent)
        self.combo = combo
        self.recording = False
        self.held: list[str] = []
        self.caps = Keycaps(combo, 10)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        self.hint = QLabel("Press keys...")
        self.hint.setStyleSheet(f"color:{MINT}; background:transparent;")
        self.hint.hide()
        lay.addWidget(self.caps)
        lay.addWidget(self.hint)
        lay.addStretch(1)
        self._fit()
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click, then press the keys you want to hold for push-to-talk")
        self.clicked.connect(self._start)

    def _start(self):
        self.recording = True
        self.held = []
        self.caps.hide()
        self.hint.show()
        self.setStyleSheet(f"border-color:{MINT};")
        self.grabKeyboard()

    def _name(self, e):
        if e.key() in _QT_TO_NAME:
            return _QT_TO_NAME[e.key()]
        if Qt.Key_F1 <= e.key() <= Qt.Key_F24:
            return f"f{e.key() - Qt.Key_F1 + 1}"
        t = QKeySequence(e.key()).toString().lower()
        return t or None

    def keyPressEvent(self, e):
        if not self.recording:
            return super().keyPressEvent(e)
        if e.key() == Qt.Key_Escape:
            return self._finish(None)
        n = self._name(e)
        if n and n not in self.held:
            self.held.append(n)
            self.hint.setText(" + ".join(KEY_LABELS.get(k, k.title()) for k in self.held))

    def keyReleaseEvent(self, e):
        if self.recording and self.held and not e.isAutoRepeat():
            order = ["ctrl", "alt", "shift", "windows"]
            keys = sorted(self.held, key=lambda k: order.index(k) if k in order else 9)
            self._finish("+".join(keys))

    def _finish(self, combo):
        self.releaseKeyboard()
        self.recording = False
        self.setStyleSheet("")
        self.hint.hide()
        self.hint.setText("Press keys...")
        if combo:
            self.combo = combo
            self.caps.set_combo(combo)
            self.changed.emit(combo)
        self.caps.show()
        self._fit()

    def _fit(self):
        self.setFixedSize(max(self.caps.width(), 120) + 22, self.caps.height() + 14)
