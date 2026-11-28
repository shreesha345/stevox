"""End-to-end desktop test: real app process, real OS-level hotkey, real paste into a test-owned window.

    .venv\\Scripts\\python tests\\manual\\e2e_desktop.py

Uses --fake-mic so no voice is needed. Briefly takes over the keyboard.
SAFETY: keystrokes only ever go to a text window this test creates itself (unique title, its own
process). Before every keystroke the test checks that window is in front, and aborts otherwise.
It never searches for or touches any other window (e.g. your open editors).
"""
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import keyboard
import pyperclip
import soundfile as sf

from stevox.desktop import paths, winutil

user32 = ctypes.WinDLL("user32", use_last_error=True)
CLIP = os.path.join(ROOT, "eval", "audio", "flag_bug.wav")
ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("OK  " if cond else "FAIL"), label, extra, flush=True)


def wait_state(prefix, timeout):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if paths.STATE.read_text(encoding="utf-8").startswith(prefix):
                return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


TARGET_TITLE = f"stevox-e2e-target-{os.getpid()}"
TARGET_SRC = r"""
import sys, tkinter as tk
r = tk.Tk(); r.title(sys.argv[1]); r.geometry("600x200+200+200")
t = tk.Text(r); t.pack(fill="both", expand=True); t.focus_set()
out = sys.argv[2]
def dump():
    open(out, "w", encoding="utf-8").write(t.get("1.0", "end-1c")); r.after(200, dump)
dump(); r.mainloop()
"""


def guard(hwnd):
    """Abort unless OUR target window is in front. Called before every injected keystroke."""
    fg = winutil.foreground()
    if fg != hwnd or winutil.window_title(fg) != TARGET_TITLE:
        raise SystemExit(f"ABORT: foreground is {winutil.window_title(fg)!r}, not the test window - no keys sent")


def find_window(substr, timeout=10):
    found = []
    end = time.time() + timeout
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    while time.time() < end and not found:
        def cb(h, _):
            if user32.IsWindowVisible(h) and winutil.window_title(h) == substr:  # exact unique title only
                found.append(h)
            return True
        user32.EnumWindows(EnumProc(cb), 0)
        time.sleep(0.2)
    return found[0] if found else None


paths.STATE.write_text("", encoding="utf-8")
env = dict(os.environ, STEVOX_LOG_TO_FILE="1")
app = subprocess.Popen([sys.executable, os.path.join(ROOT, "stevox-app.pyw"), "--fake-mic", CLIP],
                       cwd=os.path.expanduser("~"), env=env)
try:
    check("app reaches Ready (started from a different working dir)", wait_state("Ready", 180))
    out_file = os.path.join(ROOT, "tests", f".e2e_target_{os.getpid()}.txt")
    target = subprocess.Popen([sys.executable, "-c", TARGET_SRC, TARGET_TITLE, out_file])
    hwnd = find_window(TARGET_TITLE)
    check("test window opened", hwnd)
    if not hwnd:
        raise SystemExit("ABORT: test window not found")
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.8)
    guard(hwnd)
    pyperclip.copy("SENTINEL-CLIPBOARD")
    read = lambda: open(out_file, encoding="utf-8").read() if os.path.exists(out_file) else ""

    dur = sf.info(CLIP).duration
    guard(hwnd); keyboard.press("ctrl"); keyboard.press("windows")
    time.sleep(0.8)
    check("pill did not steal focus while listening", winutil.foreground() == hwnd)
    check("state is Listening", paths.STATE.read_text(encoding="utf-8").startswith("Listening"))
    time.sleep(max(0.5, min(dur, 3) - 0.8))
    keyboard.release("windows"); keyboard.release("ctrl")
    t0 = time.time()
    check("returns to Ready", wait_state("Ready", 30))
    time.sleep(1.2)
    print(f"   (release -> ready {time.time() - t0:.2f}s)")
    fg = winutil.foreground()
    check("test window still foreground (no Start menu)", fg == hwnd, f"fg class={winutil.window_class(fg)!r}")
    check("user clipboard restored", pyperclip.paste() == "SENTINEL-CLIPBOARD")
    text = read()
    print("   pasted text:", repr(text))
    check("instruction pasted", "quiet" in text.lower() and "config" in text.lower())

    # hands-free: hold + space, release, press again
    guard(hwnd); keyboard.press("ctrl"); keyboard.press("windows"); time.sleep(0.4)
    keyboard.send("space"); time.sleep(0.2)
    keyboard.release("windows"); keyboard.release("ctrl")
    time.sleep(1.0)
    check("hands-free keeps listening after release", paths.STATE.read_text(encoding="utf-8").startswith("Listening"))
    guard(hwnd); keyboard.press("ctrl"); keyboard.press("windows"); time.sleep(0.1)
    keyboard.release("windows"); keyboard.release("ctrl")
    check("hands-free finishes", wait_state("Ready", 30))
    time.sleep(1.2)
    text2 = read()
    check("hands-free result pasted (2nd instruction appended)", text2.lower().count("quiet") >= 2, repr(text2[-120:]))
    check("test window still in front", winutil.foreground() == hwnd)
    target.terminate()
    try:
        os.remove(out_file)
    except OSError:
        pass
    check("history recorded", paths.HISTORY.exists() and len(paths.HISTORY.read_text(encoding="utf-8").splitlines()) >= 2)
finally:
    app.terminate()
    try:
        app.wait(5)
    except Exception:
        app.kill()
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
