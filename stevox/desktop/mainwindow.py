"""Main window: sidebar + Home / History / Vocabulary / Writing style / Settings."""
from __future__ import annotations

import json
import time

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLineEdit, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from . import paths
from .settings import Settings
from .theme import (MINT, MUTED, QSS, RED, VIOLET, AMBER, HotkeyRecorder, Keycaps, LevelMeter, Toggle, card,
                    dark_titlebar, label)


# ------------------------------------------------------------------ history storage
def load_history(limit=1000) -> list[dict]:
    if not paths.HISTORY.exists():
        return []
    rows = []
    for line in paths.HISTORY.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows[::-1]


def append_history(entry: dict):
    with paths.HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _esc(t: str) -> str:
    import html
    return html.escape(t)


def update_history(ts: float, **fields):
    if not paths.HISTORY.exists():
        return
    lines = paths.HISTORY.read_text(encoding="utf-8").splitlines()
    for i in range(len(lines) - 1, max(-1, len(lines) - 50), -1):
        try:
            r = json.loads(lines[i])
        except Exception:
            continue
        if r.get("ts") == ts:
            r.update(fields)
            lines[i] = json.dumps(r, ensure_ascii=False)
            paths.HISTORY.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return


def _when(ts: float) -> str:
    d = time.time() - ts
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    if time.strftime("%Y%m%d", time.localtime(ts)) == time.strftime("%Y%m%d"):
        return time.strftime("today %H:%M", time.localtime(ts))
    return time.strftime("%b %d, %H:%M", time.localtime(ts))


def logo_pixmap(size=28, color=MINT) -> QPixmap:
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(QColor(0, 0, 0, 0))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1f2a26"))
    p.drawRoundedRect(0, 0, size, size, size * 0.3, size * 0.3)
    p.setBrush(QColor(color))
    bars = [0.35, 0.7, 1.0, 0.55, 0.3]
    bw = size / 11
    for i, b in enumerate(bars):
        h = (size * 0.6) * b
        x = size * 0.2 + i * bw * 1.6
        p.drawRoundedRect(x, (size - h) / 2, bw, h, bw / 2, bw / 2)
    p.end()
    return pm


# ------------------------------------------------------------------ pieces
class EntryCard(QFrame):
    def __init__(self, r: dict, compact=False):
        super().__init__()
        self.setObjectName("card")
        self.text = r.get("text", "")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 12, 12)
        lay.setSpacing(6)
        top = QHBoxLayout()
        meta = f"{_when(r.get('ts', 0))}  ·  {r.get('spoken_s', 0):.0f}s speech  ·  {r.get('latency', 0):.2f}s"
        if r.get("app") and not compact:
            meta += f"  ·  {r['app'][:38]}"
        top.addWidget(label(meta, "small"))
        top.addStretch(1)
        self.copy = QPushButton("Copy")
        self.copy.setObjectName("ghost")
        self.copy.setCursor(Qt.PointingHandCursor)
        self.copy.clicked.connect(self._copy)
        top.addWidget(self.copy)
        lay.addLayout(top)
        body = label(self.text if not compact or len(self.text) < 220 else self.text[:217] + "...", None, True)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body.setStyleSheet("font-size: 10.5pt; line-height: 140%;")
        lay.addWidget(body)
        self.transcript = r.get("transcript", "")
        if self.transcript and not compact:
            row = QHBoxLayout()
            said = label(f"<span style='color:{MUTED}'>You said:</span> <i>{_esc(self.transcript)}</i>", "small", True)
            said.setTextFormat(Qt.RichText)
            said.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(said, 1)
            self.copy_t = QPushButton("Copy transcript")
            self.copy_t.setObjectName("ghost")
            self.copy_t.setCursor(Qt.PointingHandCursor)
            self.copy_t.clicked.connect(lambda: self._copy(self.transcript, self.copy_t, "Copy transcript"))
            row.addWidget(self.copy_t, 0, Qt.AlignTop)
            lay.addLayout(row)

    def _copy(self, text=None, button=None, label_text="Copy"):
        button = button or self.copy
        QGuiApplication.clipboard().setText(text if isinstance(text, str) else self.text)
        button.setText("Copied")
        QTimer.singleShot(1200, lambda: button.setText(label_text))


def stat_card(title: str, value: str, sub: str = "") -> tuple[QFrame, object]:
    c = card()
    l = QVBoxLayout(c)
    l.setContentsMargins(16, 14, 16, 14)
    l.setSpacing(2)
    l.addWidget(label(title, "small"))
    v = label(value, "stat")
    l.addWidget(v)
    s = label(sub, "small")
    l.addWidget(s)
    return c, (v, s)


def scroll(widget: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(widget)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return sa


def page() -> tuple[QWidget, QVBoxLayout]:
    w = QWidget()
    w.setObjectName("page")
    l = QVBoxLayout(w)
    l.setContentsMargins(36, 30, 36, 30)
    l.setSpacing(18)
    return w, l


def setting_row(title: str, desc: str, control: QWidget) -> QWidget:
    w = QWidget()
    l = QHBoxLayout(w)
    l.setContentsMargins(0, 8, 0, 8)
    t = QVBoxLayout()
    t.setSpacing(2)
    t.addWidget(label(title, None))
    if desc:
        t.addWidget(label(desc, "small", True))
    l.addLayout(t, 1)
    l.addSpacing(16)
    l.addWidget(control, 0, Qt.AlignVCenter)
    return w


def divider() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet("background:#23232d;")
    return f


# ------------------------------------------------------------------ main window
class MainWindow(QWidget):
    settings_saved = Signal(object)
    quit_requested = Signal()

    def __init__(self, settings: Settings, devices: list[str], level_fn=None):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("stevox")
        self.setWindowIcon(QIcon(logo_pixmap(32)))
        self.resize(1020, 680)
        self.setMinimumSize(860, 560)
        self.setStyleSheet(QSS)
        self.s = settings
        self.devices = devices
        self.level_fn = level_fn
        self.status = ("Loading model", VIOLET)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- sidebar
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(220)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(16, 22, 16, 18)
        sl.setSpacing(4)
        brand = QHBoxLayout()
        lg = label("")
        lg.setPixmap(logo_pixmap(30))
        brand.addWidget(lg)
        name = label("stevox", None)
        name.setStyleSheet("font-size: 14pt; font-weight: 700; letter-spacing: 0.5px;")
        brand.addWidget(name)
        brand.addStretch(1)
        sl.addLayout(brand)
        sl.addSpacing(6)
        sl.addWidget(label("Voice → clear instructions\nfor coding agents", "small"))
        sl.addSpacing(18)

        self.stack = QStackedWidget()
        self.nav = QButtonGroup(self)
        self.pages = {}
        for i, (key, title) in enumerate([("home", "Home"), ("history", "History"), ("vocab", "Vocabulary"),
                                          ("style", "Writing style"), ("settings", "Settings")]):
            b = QPushButton(f"   {title}")
            b.setObjectName("nav")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.nav.addButton(b, i)
            sl.addWidget(b)
            self.pages[key] = i
        self.nav.idClicked.connect(self._go)
        sl.addStretch(1)

        self.status_card = card()
        stl = QVBoxLayout(self.status_card)
        stl.setContentsMargins(12, 10, 12, 10)
        stl.setSpacing(2)
        self.status_lbl = label("● Loading model", None)
        stl.addWidget(self.status_lbl)
        self.status_sub = label("Gemma 4 E2B · int4 · local GPU", "small")
        stl.addWidget(self.status_sub)
        sl.addWidget(self.status_card)
        sl.addSpacing(8)
        stop = QPushButton("Quit stevox")
        stop.setObjectName("ghost")
        stop.setCursor(Qt.PointingHandCursor)
        stop.setToolTip("Stop stevox completely: hotkey off, microphone closed, GPU memory freed")
        stop.clicked.connect(self.quit_requested.emit)
        sl.addWidget(stop)
        root.addWidget(side)
        root.addWidget(self.stack, 1)

        self._build_home()
        self._build_history()
        self._build_vocab()
        self._build_style()
        self._build_settings()
        self._go(0)
        self.nav.button(0).setChecked(True)

        self.meter_timer = QTimer(self)
        self.meter_timer.timeout.connect(self._tick)
        self.meter_timer.start(50)

    # ---------------------------------------------------------- public
    def set_status(self, text: str, kind: str):
        color = {"ready": MINT, "rec": RED, "busy": VIOLET, "loading": VIOLET, "paused": MUTED}.get(kind, MUTED)
        self.status_lbl.setText(f"<span style='color:{color}'>●</span>&nbsp; {text}")

    def refresh(self):
        rows = load_history()
        self._fill_stats(rows)
        self._fill_recent(rows)
        self._fill_history(rows)

    def show_page(self, key: str):
        i = self.pages[key]
        self.nav.button(i).setChecked(True)
        self._go(i)
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, e):
        # closing the window keeps stevox running in the tray; use "Quit stevox" to stop it
        e.ignore()
        self.hide()

    def showEvent(self, e):
        dark_titlebar(self)
        self.refresh()
        super().showEvent(e)

    # ---------------------------------------------------------- pages
    def _go(self, i):
        self.stack.setCurrentIndex(i)
        if i in (0, 1):
            self.refresh()

    def _build_home(self):
        w, l = page()
        hour = time.localtime().tm_hour
        greet = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
        l.addWidget(label(greet, "h1"))

        hero = card()
        hero.setStyleSheet("QFrame#card { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #17221e, stop:1 #16161d); }")
        hl = QHBoxLayout(hero)
        hl.setContentsMargins(22, 20, 22, 20)
        txt = QVBoxLayout()
        txt.setSpacing(6)
        txt.addWidget(label("Hold to talk. Release to paste.", "h2"))
        txt.addWidget(label("Speak naturally in any app. stevox turns it into a short, direct instruction "
                            "for your coding agent and pastes it where your cursor is.", "muted", True))
        tips = QHBoxLayout()
        tips.setSpacing(8)
        for t in ("Space while holding = hands-free", "Esc = cancel", "Runs 100% on your GPU"):
            tips.addWidget(label(t, "pill"))
        tips.addStretch(1)
        txt.addSpacing(4)
        txt.addLayout(tips)
        hl.addLayout(txt, 1)
        hl.addSpacing(20)
        self.home_caps = Keycaps(self.s.hotkey, 14)
        hl.addWidget(self.home_caps, 0, Qt.AlignVCenter)
        l.addWidget(hero)

        grid = QGridLayout()
        grid.setSpacing(14)
        self.stats = {}
        for i, (k, t) in enumerate([("count", "Dictations"), ("minutes", "Speaking time"),
                                    ("saved", "Words sent"), ("latency", "Avg. turnaround")]):
            c, refs = stat_card(t, "–")
            self.stats[k] = refs
            grid.addWidget(c, 0, i)
        l.addLayout(grid)

        tryc = card()
        tl = QVBoxLayout(tryc)
        tl.setContentsMargins(18, 16, 18, 16)
        tl.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(label("Try it here", "h2"))
        row.addStretch(1)
        row.addWidget(label("Click the box, hold your hotkey, and talk", "small"))
        tl.addLayout(row)
        self.try_box = QPlainTextEdit()
        self.try_box.setPlaceholderText("e.g. “um so can you like go into the auth file and kind of make the login "
                                        "thing use the new hook, if that makes sense”")
        self.try_box.setFixedHeight(90)
        tl.addWidget(self.try_box)
        l.addWidget(tryc)

        rh = QHBoxLayout()
        rh.addWidget(label("Recent", "h2"))
        rh.addStretch(1)
        allb = QPushButton("View all")
        allb.setObjectName("ghost")
        allb.clicked.connect(lambda: self.show_page("history"))
        rh.addWidget(allb)
        l.addLayout(rh)
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(10)
        l.addLayout(self.recent_box)
        l.addStretch(1)
        self.stack.addWidget(scroll(w))

    def _build_history(self):
        w, l = page()
        top = QHBoxLayout()
        top.addWidget(label("History", "h1"))
        top.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search dictations…")
        self.search.setFixedWidth(260)
        self.search.textChanged.connect(lambda _: self._fill_history(load_history()))
        top.addWidget(self.search)
        clear = QPushButton("Clear all")
        clear.clicked.connect(self._clear_history)
        top.addWidget(clear)
        l.addLayout(top)
        self.hist_sub = label("", "muted")
        l.addWidget(self.hist_sub)
        self.hist_box = QVBoxLayout()
        self.hist_box.setSpacing(10)
        l.addLayout(self.hist_box)
        l.addStretch(1)
        self.stack.addWidget(scroll(w))

    def _build_vocab(self):
        w, l = page()
        l.addWidget(label("Vocabulary", "h1"))
        l.addWidget(label("Names the model should spell exactly: your libraries, files, functions, services. "
                          "One per line. It is only used when you actually say the word.", "muted", True))
        c = card()
        cl = QVBoxLayout(c)
        cl.setContentsMargins(18, 16, 18, 16)
        self.vocab = QPlainTextEdit()
        self.vocab.setPlainText(paths.VOCAB.read_text(encoding="utf-8") if paths.VOCAB.exists() else "")
        self.vocab.setPlaceholderText("useAuth\nparseConfig\nUsersController\nSupabase\nTurborepo")
        cl.addWidget(self.vocab)
        row = QHBoxLayout()
        self.vocab_note = label("", "small")
        row.addWidget(self.vocab_note)
        row.addStretch(1)
        sv = QPushButton("Save vocabulary")
        sv.setObjectName("primary")
        sv.clicked.connect(self._save_vocab)
        row.addWidget(sv)
        cl.addLayout(row)
        l.addWidget(c, 1)
        self.stack.addWidget(w)

    def _build_style(self):
        w, l = page()
        l.addWidget(label("Writing style", "h1"))
        l.addWidget(label("Your speech is rewritten in Simplified Technical English (ASD-STE100 style): "
                          "imperative, one instruction per sentence, short common words. Code names, paths and "
                          "numbers are kept exactly.", "muted", True))
        ex = card()
        el = QGridLayout(ex)
        el.setContentsMargins(18, 16, 18, 16)
        el.setHorizontalSpacing(18)
        el.addWidget(label("YOU SAY", "small"), 0, 0)
        el.addWidget(label("YOUR AGENT GETS", "small"), 0, 1)
        say = label("“So I was thinking, uh, the parse config function is kind of failing when you pass the "
                    "verbose flag… actually no, wait, it's the quiet flag.”", "muted", True)
        get = label("Fix the <span style='color:#3ddc97'>parseConfig</span> function. Check the "
                    "<span style='color:#3ddc97'>quiet</span> flag.", None, True)
        get.setTextFormat(Qt.RichText)
        get.setStyleSheet("font-size: 11pt;")
        el.addWidget(say, 1, 0)
        el.addWidget(get, 1, 1)
        l.addWidget(ex)

        c = card()
        cl = QVBoxLayout(c)
        cl.setContentsMargins(18, 8, 18, 8)
        self.ste_toggle = Toggle(self.s.use_ste_dictionary)
        self.ste_toggle.toggled.connect(lambda v: self._set("use_ste_dictionary", v))
        n = self._dict_counts()
        desc = (f"{n[0]:,} approved words · {n[1]:,} words with STE alternatives. "
                "Approved verbs guide the model; unapproved words are reported.") if n else \
            "No dictionary yet. Run tools\\import_ste_vocab.py to build ste_dictionary.csv."
        cl.addWidget(setting_row("Use the ASD-STE100 dictionary", desc, self.ste_toggle))
        l.addWidget(c)
        l.addStretch(1)
        self.stack.addWidget(w)

    def _build_settings(self):
        w, l = page()
        l.addWidget(label("Settings", "h1"))

        c = card()
        cl = QVBoxLayout(c)
        cl.setContentsMargins(18, 8, 18, 8)
        cl.setSpacing(0)
        self.hk = HotkeyRecorder(self.s.hotkey)
        self.hk.changed.connect(self._set_hotkey)
        cl.addWidget(setting_row("Push-to-talk shortcut", "Hold to talk, release to paste. Click to change.", self.hk))
        cl.addWidget(divider())
        mic = QWidget()
        ml = QVBoxLayout(mic)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)
        self.mic = QComboBox()
        self.mic.addItem("System default")
        self.mic.addItems(self.devices)
        self.mic.setCurrentText(self.s.mic_device or "System default")
        self.mic.setMinimumWidth(260)
        self.mic.currentTextChanged.connect(lambda t: self._set("mic_device", "" if t == "System default" else t))
        self.meter = LevelMeter()
        ml.addWidget(self.mic)
        ml.addWidget(self.meter)
        cl.addWidget(setting_row("Microphone", "Speak to test the level.", mic))
        l.addWidget(c)

        c2 = card()
        c2l = QVBoxLayout(c2)
        c2l.setContentsMargins(18, 8, 18, 8)
        c2l.setSpacing(0)
        rows = [
            ("auto_paste", "Paste into the active app", "Otherwise the text is only copied to the clipboard."),
            ("keep_mic_open", "Never clip the first word", "Keeps the microphone open so audio from just before "
                                                           "the key press is included."),
            ("save_transcript", "Also keep what you said", "Writes the exact transcript right after pasting the "
                                                            "instruction and shows it in History. Pasting stays just as fast."),
            ("use_finetuned", "Use the fine-tuned model", "The stevox version of Gemma 4 E2B, trained to hear whispers and "
                                                          "quiet speech. Get it with: python tools/get_model.py"),
            ("sounds", "Sound effects", "Soft start/stop sounds."),
            ("show_idle_pill", "Show the idle pill", "A small bar at the bottom of the screen while stevox waits."),
            ("start_with_windows", "Start with Windows", "Launch stevox in the tray when you sign in."),
        ]
        for i, (key, title, desc) in enumerate(rows):
            t = Toggle(getattr(self.s, key))
            t.toggled.connect(lambda v, k=key: self._set(k, v))
            if i:
                c2l.addWidget(divider())
            c2l.addWidget(setting_row(title, desc, t))
        l.addWidget(c2)
        foot = label(f"Data: {paths.DATA}", "small")
        foot.setTextInteractionFlags(Qt.TextSelectableByMouse)
        l.addWidget(foot)
        l.addStretch(1)
        self.stack.addWidget(scroll(w))

    # ---------------------------------------------------------- data
    def _fill_stats(self, rows):
        n = len(rows)
        mins = sum(r.get("spoken_s", 0) for r in rows) / 60
        words = sum(r.get("out_words", len(r.get("text", "").split())) for r in rows)
        lat = [r.get("latency", 0) for r in rows if r.get("latency")]
        self.stats["count"][0].setText(f"{n}")
        self.stats["count"][1].setText("all time")
        self.stats["minutes"][0].setText(f"{mins:.1f} min")
        self.stats["minutes"][1].setText("of speech converted")
        self.stats["saved"][0].setText(f"{words:,}")
        spoken_est = sum(r.get("spoken_s", 0) for r in rows) * 2.5  # ~150 words/min speaking rate
        self.stats["saved"][1].setText(f"≈{100 * (1 - words / spoken_est):.0f}% fewer than spoken" if spoken_est > words > 0 else "words pasted")
        self.stats["latency"][0].setText(f"{sum(lat) / len(lat):.2f}s" if lat else "–")
        self.stats["latency"][1].setText("release → pasted")

    def _clear_layout(self, lay):
        while lay.count():
            it = lay.takeAt(0)
            w = it.widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _empty(self, text):
        c = card()
        cl = QVBoxLayout(c)
        cl.setContentsMargins(18, 22, 18, 22)
        e = label(text, "muted")
        e.setAlignment(Qt.AlignCenter)
        cl.addWidget(e)
        return c

    def _fill_recent(self, rows):
        self._clear_layout(self.recent_box)
        if not rows:
            self.recent_box.addWidget(self._empty("Nothing yet — hold your shortcut and say something."))
        for r in rows[:4]:
            self.recent_box.addWidget(EntryCard(r, compact=True))

    def _fill_history(self, rows):
        self._clear_layout(self.hist_box)
        q = self.search.text().strip().lower()
        shown = [r for r in rows if q in (r.get("text", "") + " " + r.get("transcript", "")).lower()] if q else rows
        self.hist_sub.setText(f"{len(shown)} of {len(rows)} dictations" if q else f"{len(rows)} dictations")
        if not shown:
            self.hist_box.addWidget(self._empty("No matches." if q else "Your dictations will appear here."))
        for r in shown[:200]:
            self.hist_box.addWidget(EntryCard(r))

    def _clear_history(self):
        paths.HISTORY.write_text("", encoding="utf-8")
        self.refresh()

    def _dict_counts(self):
        if not paths.STE_DICT.exists():
            return None
        a = b = 0
        for line in paths.STE_DICT.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split(",")
            if len(parts) > 1:
                a += parts[1] == "approved"
                b += parts[1] == "not_approved"
        return a, b

    # ---------------------------------------------------------- settings
    def _set(self, key, value):
        setattr(self.s, key, value)
        self.s.save()
        self.settings_saved.emit(self.s)

    def _set_hotkey(self, combo):
        self.home_caps.set_combo(combo)
        self._set("hotkey", combo)

    def _save_vocab(self):
        paths.VOCAB.write_text(self.vocab.toPlainText().strip() + "\n", encoding="utf-8")
        n = len([x for x in self.vocab.toPlainText().splitlines() if x.strip()])
        self.vocab_note.setText(f"Saved · {n} terms")
        self.settings_saved.emit(self.s)

    def _tick(self):
        if self.isVisible() and self.stack.currentIndex() == self.pages["settings"] and self.level_fn:
            self.meter.set_level(float(self.level_fn() or 0.0))
