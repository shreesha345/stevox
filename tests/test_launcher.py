r"""Launcher + start/stop test for stevox.exe. Sends NO keystrokes and installs NO keyboard hook.

    .venv\Scripts\python tests\test_launcher.py

Runs an isolated copy (own instance name, own APPDATA folder), so it does not touch a stevox you
already have running. Loads the model once (~2 GB GPU) and stops it again.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "stevox.exe"
DATA = Path(tempfile.mkdtemp(prefix="stevox-test-"))
ENV = dict(os.environ, APPDATA=str(DATA), STEVOX_INSTANCE=f"-test{os.getpid()}", STEVOX_NO_HOTKEY="1",
           STEVOX_LOG_TO_FILE="1")
os.environ.update(ENV)  # so the helpers below use the same isolated names
sys.path.insert(0, str(ROOT))
from stevox.desktop import paths, winutil  # noqa: E402
from stevox.desktop.settings import Settings  # noqa: E402

ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("OK  " if cond else "FAIL"), label, extra, flush=True)


def state():
    try:
        return paths.STATE.read_text(encoding="utf-8")
    except OSError:
        return ""


def wait(pred, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.25)
    return False


def running():
    h = winutil.single_instance()
    if h is None:
        return True
    winutil.kernel32.CloseHandle(h)
    return False


paths.DATA.mkdir(parents=True, exist_ok=True)
Settings().save()  # not a first run -> no window pops up with --tray
check("stevox.exe exists", EXE.exists())
check("not running before the test", not running())

t0 = time.time()
r = subprocess.run([str(EXE), "--stop"], env=ENV, timeout=30)
check("--stop when nothing runs exits 0", r.returncode == 0)

subprocess.Popen([str(EXE), "--tray", "--fake-mic", str(ROOT / "eval" / "audio" / "flag_bug.wav")], env=ENV)
check("instance started (lock held)", wait(running, 30))
ready = wait(lambda: state().startswith("Ready"), 300)
check("model loaded, state Ready", ready, f"({time.time() - t0:.0f}s, state={state()!r})")

r = subprocess.run([str(EXE), "--tray"], env=ENV, timeout=60)
time.sleep(1)
check("second launch exits and the first keeps running", r.returncode == 0 and running() and state().startswith("Ready"))

t1 = time.time()
r = subprocess.run([str(EXE), "--stop"], env=ENV, timeout=40)
check("--stop exits 0", r.returncode == 0, f"({time.time() - t1:.1f}s)")
check("instance is gone", wait(lambda: not running(), 10))
check("state is Stopped", state().startswith("Stopped"), repr(state()))

log = paths.LOG.read_text(encoding="utf-8", errors="replace") if paths.LOG.exists() else ""
check("no traceback in log", "Traceback" not in log, "" if "Traceback" not in log else log[-1500:])
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
