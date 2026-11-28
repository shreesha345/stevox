"""Global push-to-talk hotkey state machine (low-level keyboard hook via the `keyboard` package).

  hold combo            -> record while held, convert on release
  hold combo + Space    -> hands-free (locked); press combo again to finish
  Esc while recording   -> cancel
  tap shorter than min_hold_ms -> ignored

The hook callback only updates state and calls the emit functions (which must be thread-safe,
e.g. Qt signals). Windows silently drops low-level hooks whose callbacks are slow.
"""
from __future__ import annotations

import threading
import time

from . import winutil

_ALIASES = {
    "left ctrl": "ctrl", "right ctrl": "ctrl", "control": "ctrl",
    "left windows": "windows", "right windows": "windows", "win": "windows", "left win": "windows",
    "alt gr": "alt", "left alt": "alt", "right alt": "alt", "left shift": "shift", "right shift": "shift",
    "escape": "esc", "spacebar": "space",
}


def norm(name: str | None) -> str:
    n = (name or "").lower()
    return _ALIASES.get(n, n)


class Hotkey:
    IDLE, HOLD, LOCKED = "idle", "hold", "locked"

    def __init__(self, combo: str, on_start, on_stop, on_cancel, on_lock, min_hold_ms=300):
        self.set_combo(combo)
        self.on_start, self.on_stop, self.on_cancel, self.on_lock = on_start, on_stop, on_cancel, on_lock
        self.min_hold = min_hold_ms / 1000
        self.state = self.IDLE
        self.enabled = True
        self.down: set[str] = set()
        self._t0 = 0.0
        self._ignore_release = False
        self._hook = None

    def set_combo(self, combo: str):
        self.keys = {norm(k.strip()) for k in combo.split("+") if k.strip()}

    def install(self):
        import keyboard
        self._hook = keyboard.hook(self._on_event)

    def uninstall(self):
        import keyboard
        if self._hook is not None:
            keyboard.unhook(self._hook)
            self._hook = None

    def _combo_down(self) -> bool:
        return self.keys <= self.down

    def _on_event(self, e):
        name = norm(e.name)
        if not name or name == "unknown":
            return
        if e.event_type == "down":
            first = name not in self.down
            self.down.add(name)
            if not first:
                return  # auto-repeat
            self._on_down(name)
        else:
            self.down.discard(name)
            self._on_up(name)

    def _on_down(self, name):
        if not self.enabled:
            return
        if self.state == self.IDLE and name in self.keys and self._combo_down():
            self.state = self.HOLD
            self._t0 = time.time()
            if "windows" in self.keys:  # stop Windows treating the release as a bare Win tap
                threading.Thread(target=winutil.tap_dummy_key, daemon=True).start()
            self.on_start()
        elif self.state == self.HOLD and name == "space":
            self.state = self.LOCKED
            self._ignore_release = True
            self.on_lock()
        elif self.state == self.LOCKED and name in self.keys and self._combo_down():
            self.state = self.IDLE
            self._ignore_release = True
            if "windows" in self.keys:
                threading.Thread(target=winutil.tap_dummy_key, daemon=True).start()
            self.on_stop()
        elif self.state in (self.HOLD, self.LOCKED) and name == "esc":
            self.state = self.IDLE
            self.on_cancel()

    def _on_up(self, name):
        if name in self.keys and self._ignore_release and not (self.keys & self.down):
            self._ignore_release = False
            return
        if self.state == self.HOLD and name in self.keys:
            self.state = self.IDLE
            if time.time() - self._t0 < self.min_hold:
                self.on_cancel()
            else:
                self.on_stop()

    def reset(self):
        self.state = self.IDLE
        self.down.clear()
