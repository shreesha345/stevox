"""stevox desktop: tray app with push-to-talk, floating pill, auto-paste, history and settings.

    .venv\\Scripts\\pythonw.exe stevox-app.pyw            (no console)
    .venv\\Scripts\\python -m stevox.desktop           (with console, for debugging)
    ... --fake-mic clip.wav                          (feed a file instead of the mic; for tests)
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import traceback
import wave

import numpy as np

from . import paths


def _setup_logging():
    if sys.stdout is None or sys.stderr is None or os.environ.get("STEVOX_LOG_TO_FILE"):
        f = open(paths.LOG, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f
    print(f"\n==== stevox start {time.strftime('%Y-%m-%d %H:%M:%S')} ====", flush=True)


def _write_state(s: str):
    try:
        paths.STATE.write_text(s, encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------- sounds
def _make_sounds():
    out = {}
    for name, (f0, f1) in {"start": (660, 880), "stop": (880, 620), "error": (300, 220)}.items():
        p = paths.DATA / f"{name}.wav"
        if not p.exists():
            sr, dur = 22050, 0.09
            t = np.arange(int(sr * dur)) / sr
            freq = np.linspace(f0, f1, t.size)
            tone = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.sin(np.pi * t / dur) ** 2 * 0.25
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((tone * 32767).astype(np.int16).tobytes())
        out[name] = str(p)
    return out


def _play(path):
    import winsound
    try:
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
    except Exception:
        pass


# ---------------------------------------------------------------- startup (HKCU Run)
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def set_start_with_windows(enable: bool):
    import winreg
    exe = paths.ROOT / "stevox.exe"
    if exe.exists():
        cmd = f'"{exe}" --tray'
    else:
        pyw = paths.ROOT / ".venv" / "Scripts" / "pythonw.exe"
        cmd = f'"{pyw}" "{paths.ROOT / "stevox-app.pyw"}" --tray'
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if enable:
            winreg.SetValueEx(k, "stevox", 0, winreg.REG_SZ, cmd)
        else:
            try:
                winreg.DeleteValue(k, "stevox")
            except FileNotFoundError:
                pass


def stop_running(timeout=20.0) -> int:
    """Ask the running instance to quit; wait until its single-instance mutex is gone."""
    from . import winutil
    if not winutil.signal_running_instance(winutil.STOP_EVENT):
        print("stevox is not running", flush=True)
        return 0
    end = time.time() + timeout
    while time.time() < end:
        h = winutil.single_instance()
        if h is not None:
            winutil.kernel32.CloseHandle(h)
            print("stevox stopped", flush=True)
            return 0
        time.sleep(0.2)
    print("stevox did not stop in time", flush=True)
    return 1


# ---------------------------------------------------------------- app
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-mic", help="wav file used instead of the microphone (testing)")
    ap.add_argument("--stop", action="store_true", help="stop the running stevox and exit")
    ap.add_argument("--tray", action="store_true", help="start hidden in the tray (used by start with Windows)")
    args = ap.parse_args(argv)
    _setup_logging()

    from . import winutil
    if args.stop:
        return stop_running()
    mutex = winutil.single_instance()
    if mutex is None:
        print("another instance is running; asking it to show its window", flush=True)
        if not args.tray:
            winutil.signal_running_instance()
        return 0
    show_evt = winutil.show_event()
    stop_evt = winutil.show_event(winutil.STOP_EVENT)

    from PySide6.QtCore import QObject, QThread, QTimer, Signal, Qt
    from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap, QPen
    from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

    from .audio import Recorder, input_devices
    from .hotkey import Hotkey
    from .overlay import Pill
    from .settings import Settings
    from .mainwindow import MainWindow, append_history, update_history
    from .theme import QSS
    from .worker import Worker

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True) if hasattr(Qt, "AA_EnableHighDpiScaling") else None
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("stevox")
    app.setStyleSheet(QSS)  # tray menu + dialogs share the dark theme

    settings = Settings.load()
    sounds = _make_sounds()

    def tray_icon(color: str) -> QIcon:
        pm = QPixmap(64, 64); pm.fill(QColor(0, 0, 0, 0))
        p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen); p.setBrush(QColor(18, 18, 24)); p.drawRoundedRect(2, 2, 60, 60, 16, 16)
        c = QColor(color); p.setBrush(c)
        p.drawRoundedRect(24, 12, 16, 26, 8, 8)                       # mic capsule
        pen = QPen(c, 4); pen.setCapStyle(Qt.RoundCap); p.setPen(pen); p.setBrush(Qt.NoBrush)
        p.drawArc(16, 18, 32, 28, 200 * 16, 140 * 16)                 # stand
        p.drawLine(32, 46, 32, 53)
        p.end()
        return QIcon(pm)

    ICONS = {k: tray_icon(v) for k, v in
             {"loading": "#9678ff", "ready": "#3ddc97", "rec": "#ff5454", "busy": "#9678ff", "paused": "#777788"}.items()}

    from PySide6.QtCore import Slot

    class Relay(QObject):
        """Runs callables on the GUI thread. Every cross-thread entry point goes through gui()."""
        call = Signal(object, object)

        def __init__(self):
            super().__init__()
            self.call.connect(self._run, Qt.QueuedConnection)

        @Slot(object, object)
        def _run(self, fn, a):
            try:
                fn(*a)
            except Exception:
                print(traceback.format_exc(), flush=True)

    relay = Relay()

    def gui(fn, *a):
        relay.call.emit(fn, a)

    class Bridge(QObject):  # GUI -> worker (worker slots, queued by thread affinity)
        job = Signal(object); reconfigure = Signal(bool); switch_model = Signal(str)
    bridge = Bridge()

    state = {"ready": False, "recording": False, "target": 0, "target_title": "", "busy": False}
    recorder = {"r": None}

    def make_recorder():
        if recorder["r"] is not None:
            recorder["r"].close()
        try:
            recorder["r"] = Recorder(settings.mic_device, settings.keep_mic_open, args.fake_mic)
        except Exception:
            print("mic open failed:\n" + traceback.format_exc(), flush=True)
            recorder["r"] = Recorder("", False, args.fake_mic)

    make_recorder()
    pill = Pill(lambda: recorder["r"].level if recorder["r"] else 0.0, settings.show_idle_pill)
    from .theme import KEY_LABELS
    def pretty(combo):
        return " + ".join(KEY_LABELS.get(k, k.title()) for k in combo.split("+"))
    pill.set_state("loading", "Loading model")

    tray = QSystemTrayIcon(ICONS["loading"])
    tray.setToolTip("stevox - loading model")
    menu = QMenu()
    status_act = QAction("Loading model..."); status_act.setEnabled(False)
    hint_act = QAction(f"Hold {pretty(settings.hotkey)} to talk"); hint_act.setEnabled(False)
    open_act = QAction("Open stevox")
    hist_act = QAction("History")
    set_act = QAction("Settings")
    pause_act = QAction("Pause hotkey"); pause_act.setCheckable(True)
    log_act = QAction("Open log")
    quit_act = QAction("Quit stevox")
    for a in (status_act, hint_act, None, open_act, hist_act, set_act, pause_act, None, log_act, quit_act):
        menu.addSeparator() if a is None else menu.addAction(a)
    tray.setContextMenu(menu)
    tray.show()

    main_win = MainWindow(settings, input_devices(),
                          level_fn=lambda: recorder["r"].level if recorder["r"] else 0.0)
    applied = {"mic": (settings.mic_device, settings.keep_mic_open),
               "weights": paths.model_dir(settings.use_finetuned),
               "model": (settings.use_ste_dictionary, paths.VOCAB.read_text(encoding='utf-8') if paths.VOCAB.exists() else '')}

    def set_status(text, icon):
        status_act.setText(text)
        tray.setToolTip(f"stevox - {text}")
        tray.setIcon(ICONS[icon])
        main_win.set_status(text, icon)
        _write_state(text)

    # ---------------- worker thread
    thread = QThread()
    worker = Worker(settings.use_ste_dictionary)
    worker.model_dir = paths.model_dir(settings.use_finetuned)
    worker.moveToThread(thread)
    thread.started.connect(worker.load)
    bridge.job.connect(worker.convert)
    bridge.reconfigure.connect(worker.reconfigure)
    bridge.switch_model.connect(worker.switch_model)

    def on_ready(msg):
        state["ready"] = True
        set_status(msg.replace("Ready", "Ready"), "ready")
        pill.set_state("done", f"Ready  ·  hold {pretty(settings.hotkey)} to talk", hold_s=2.5)
        print("READY", msg, flush=True)

    def on_failed(tb):
        print("LOAD FAILED\n" + tb, flush=True)
        set_status("Model failed to load (see log)", "paused")
        pill.set_state("error", "Model failed to load - see log", hold_s=6)

    worker.ready.connect(lambda m: gui(on_ready, m))
    worker.failed.connect(lambda tb: gui(on_failed, tb))
    thread.start()

    # ---------------- recording flow (GUI thread)
    def start_rec():
        if not state["ready"] or state["recording"] or state["busy"]:
            if not state["ready"]:
                pill.set_state("loading", "Still loading the model...", hold_s=1.5)
            return
        state["recording"] = True
        state["target"] = winutil.foreground()
        state["target_title"] = winutil.window_title(state["target"])
        recorder["r"].start()
        pill.set_locked(False)
        pill.set_state("listening")
        set_status("Listening", "rec")
        if settings.sounds:
            _play(sounds["start"])

    def lock_rec():
        if state["recording"]:
            pill.set_locked(True)

    def cancel_rec():
        if not state["recording"]:
            return
        state["recording"] = False
        recorder["r"].cancel()
        pill.set_state("idle")
        set_status("Ready", "ready")

    def stop_rec():
        if not state["recording"]:
            return
        state["recording"] = False
        audio = recorder["r"].stop()
        if settings.sounds:
            _play(sounds["stop"])
        if audio.size < 16000 * 0.3:
            pill.set_state("idle"); set_status("Ready", "ready")
            return
        state["busy"] = True
        pill.set_state("thinking")
        set_status("Thinking", "busy")
        bridge.job.emit({"audio": audio, "spoken_s": audio.size / 16000, "ts": time.time(),
                         "want_transcript": settings.save_transcript,
                         "target": state["target"], "app": state["target_title"]})

    def on_result(job):
        state["busy"] = False
        set_status("Ready", "ready")
        text = job.get("text", "")
        if job.get("error"):
            print("CONVERT ERROR\n" + job["error"], flush=True)
            pill.set_state("error", "Something went wrong - see log", hold_s=3)
            if settings.sounds:
                _play(sounds["error"])
            return
        if not text:
            pill.set_state("copied", "No speech detected", hold_s=1.6)
            return
        in_words = len(job.get("raw", "").split())
        out_words = len(text.split())
        threading.Thread(target=deliver, args=(job, text), daemon=True).start()
        append_history({"ts": job["ts"], "text": text, "spoken_s": round(job["spoken_s"], 2),
                        "latency": round(job["latency"], 3), "app": job.get("app", ""),
                        "out_words": out_words})
        if main_win.isVisible():
            main_win.refresh()
        print(f"RESULT {job['latency']:.2f}s | {text!r}", flush=True)
        for w, alts in job.get("unapproved", []):
            print(f"  STE: '{w}' not approved -> {', '.join(alts)}", flush=True)


    def deliver(job, text):
        """Runs off the GUI thread: wait for modifiers, paste if the same window still has focus."""
        import pyperclip
        winutil.wait_modifiers_released()
        same = winutil.foreground() == job["target"]
        old = None
        try:
            old = pyperclip.paste()
        except Exception:
            pass
        pyperclip.copy(text)
        if settings.auto_paste and same:
            time.sleep(0.03)
            winutil.send_ctrl_v()
            time.sleep(0.35)
            if old is not None:
                try:
                    pyperclip.copy(old)
                except Exception:
                    pass
            gui(on_delivered, {"ok": True, "text": text})
        else:
            gui(on_delivered, {"ok": False, "text": text})

    def on_delivered(info):
        if info["ok"]:
            pill.set_state("done", " ".join(info["text"].split()), hold_s=2.2)
        else:
            pill.set_state("copied", "Copied  ·  press Ctrl+V to paste", hold_s=2.5)

    worker.result.connect(lambda job: gui(on_result, job))

    def on_transcript(t):
        update_history(t["ts"], transcript=t["transcript"])
        print(f"TRANSCRIPT | {t['transcript']!r}", flush=True)
        if main_win.isVisible():
            main_win.refresh()

    worker.transcript.connect(lambda t: gui(on_transcript, t))

    hk = Hotkey(settings.hotkey, lambda: gui(start_rec), lambda: gui(stop_rec), lambda: gui(cancel_rec),
                lambda: gui(lock_rec), settings.min_hold_ms)
    if not os.environ.get("STEVOX_NO_HOTKEY"):  # tests: never listen to the real keyboard
        hk.install()

    # ---------------- menu actions
    def show_history():
        main_win.show_page("history")

    def show_settings():
        main_win.show_page("settings")

    def show_home():
        main_win.show_page("home")

    def apply_settings(s):
        hk.set_combo(s.hotkey); hk.reset()
        hint_act.setText(f"Hold {pretty(s.hotkey)} to talk")
        pill.show_idle = s.show_idle_pill
        mic = (s.mic_device, s.keep_mic_open)
        if mic != applied["mic"]:
            applied["mic"] = mic
            make_recorder()
        model = (s.use_ste_dictionary, paths.VOCAB.read_text(encoding="utf-8") if paths.VOCAB.exists() else "")
        if model != applied["model"]:
            applied["model"] = model
            bridge.reconfigure.emit(s.use_ste_dictionary)
        weights = paths.model_dir(s.use_finetuned)
        if weights != applied["weights"]:
            applied["weights"] = weights
            state["ready"] = False
            set_status("Loading model...", "loading")
            bridge.switch_model.emit(str(weights))
        try:
            set_start_with_windows(s.start_with_windows)
        except Exception:
            print(traceback.format_exc(), flush=True)

    main_win.settings_saved.connect(apply_settings)

    def toggle_pause(checked):
        hk.enabled = not checked
        if checked:
            set_status("Paused", "paused")
        elif state["ready"]:
            set_status("Ready", "ready")

    def quit_app():
        if state.get("quitting"):
            return
        state["quitting"] = True
        print("stopping", flush=True)
        main_win.hide(); pill.hide()
        hk.uninstall()
        if recorder["r"]:
            recorder["r"].close()
        tray.hide()
        thread.quit(); thread.wait(2000)
        _write_state("Stopped")
        app.quit()

    open_act.triggered.connect(show_home)
    hist_act.triggered.connect(show_history)
    set_act.triggered.connect(show_settings)
    pause_act.toggled.connect(toggle_pause)
    log_act.triggered.connect(lambda: os.startfile(str(paths.LOG)))
    quit_act.triggered.connect(quit_app)
    tray.activated.connect(lambda r: show_home() if r in (QSystemTrayIcon.DoubleClick, QSystemTrayIcon.Trigger) else None)

    # stuck-modifier guard: if Windows lost a key-up (lock screen, UAC), resync the hook's key set
    def resync():
        if not hk.down:
            return
        if not winutil.modifiers_down() and not state["recording"]:
            hk.down.clear()
    t = QTimer(); t.timeout.connect(resync); t.start(2000)

    set_status("Loading model", "loading")
    first_run = not paths.SETTINGS.exists()
    if first_run or not args.tray:
        settings.save()
        show_home()
    evt_timer = QTimer(); evt_timer.timeout.connect(lambda: show_home() if winutil.poll_event(show_evt) else None)
    evt_timer.start(300)
    stop_timer = QTimer(); stop_timer.timeout.connect(lambda: quit_app() if winutil.poll_event(stop_evt) else None)
    stop_timer.start(300)
    main_win.quit_requested.connect(quit_app)
    code = app.exec()
    # Hook, mic and worker are already shut down in quit_app. Skip the slow interpreter teardown of
    # torch/CUDA/Qt objects: the OS frees GPU memory and the single-instance mutex immediately.
    print("stopped", flush=True)
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
