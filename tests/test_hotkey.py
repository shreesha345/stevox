"""Hotkey state machine with simulated key events (no real keyboard hook)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from types import SimpleNamespace as E
from stevox.desktop import hotkey as hkmod
from stevox.desktop.hotkey import Hotkey

hkmod.winutil.tap_dummy_key = lambda: None   # don't inject keys during the test
log = []
hk = Hotkey("ctrl+windows", lambda: log.append("start"), lambda: log.append("stop"),
            lambda: log.append("cancel"), lambda: log.append("lock"), min_hold_ms=100)
def ev(name, t): hk._on_event(E(name=name, event_type=t))
def press(*ks): [ev(k, "down") for k in ks]
def release(*ks): [ev(k, "up") for k in ks]

ok = True
def check(label, want):
    global ok, log
    good = log == want; ok &= good
    print(("OK  " if good else "FAIL"), label, log, "" if good else f"(want {want})")
    log = []

press("left ctrl", "left windows"); time.sleep(0.15); release("left windows", "left ctrl"); check("hold + release (win first)", ["start", "stop"])
press("left ctrl", "left windows"); time.sleep(0.15); release("left ctrl", "left windows"); check("hold + release (ctrl first)", ["start", "stop"])
press("left ctrl", "left windows"); release("left windows", "left ctrl"); check("short tap ignored", ["start", "cancel"])
press("left ctrl", "left windows"); press("space"); release("space", "left windows", "left ctrl"); check("hands-free lock keeps recording", ["start", "lock"])
time.sleep(0.15); press("left ctrl", "left windows"); release("left windows", "left ctrl"); check("combo again finishes hands-free", ["stop"])
press("left ctrl", "left windows"); press("esc"); release("esc", "left windows", "left ctrl"); check("esc cancels", ["start", "cancel"])
press("left windows"); release("left windows"); press("left ctrl"); release("left ctrl"); check("single keys do nothing", [])
press("left ctrl", "left windows"); ev("left windows", "down"); ev("left windows", "down"); time.sleep(0.15); release("left windows", "left ctrl"); check("auto-repeat ignored", ["start", "stop"])
hk.enabled = False; press("left ctrl", "left windows"); release("left windows", "left ctrl"); check("paused", []); hk.enabled = True
hk.set_combo("f9"); press("f9"); time.sleep(0.15); release("f9"); check("single-key combo f9", ["start", "stop"])
print("ALL OK" if ok else "FAILURES"); sys.exit(0 if ok else 1)
