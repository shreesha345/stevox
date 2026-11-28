"""Win32 helpers: foreground window, no-activate overlay styles, single instance, Start-menu suppression, paste."""
from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_LAYERED = 0x00080000
KEYEVENTF_KEYUP = 0x0002
VK_DUMMY = 0xE8  # unassigned virtual key: breaks the "Win tapped alone" -> Start menu gesture
ERROR_ALREADY_EXISTS = 183

user32.GetForegroundWindow.restype = wintypes.HWND
for _f in ("CreateMutexW", "CreateEventW", "OpenEventW"):
    getattr(kernel32, _f).restype = wintypes.HANDLE
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.SetEvent.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
kernel32.CreateMutexW.restype = wintypes.HANDLE


def foreground() -> int:
    return int(user32.GetForegroundWindow() or 0)


def window_title(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, buf, 256)
    return buf.value


def window_class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def make_overlay(hwnd: int):
    """Never take focus, no taskbar button, mouse clicks pass through."""
    style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    style |= WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_LAYERED
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)


def single_instance(name=None):
    """Returns a handle if we're the only instance, else None."""
    name = name or r"Local\stevox-desktop" + os.environ.get("STEVOX_INSTANCE", "")
    ctypes.set_last_error(0)
    h = kernel32.CreateMutexW(None, False, name)
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        if h:
            kernel32.CloseHandle(h)  # don't keep someone else's mutex alive
        return None
    return h


_SUFFIX = os.environ.get("STEVOX_INSTANCE", "")  # tests run an isolated copy next to a real one
SHOW_EVENT = r"Local\stevox-show" + _SUFFIX
STOP_EVENT = r"Local\stevox-stop" + _SUFFIX


def show_event(name=SHOW_EVENT):
    """Auto-reset event the running instance polls; another process sets it (show window / stop)."""
    return kernel32.CreateEventW(None, False, False, name)


def poll_event(h) -> bool:
    return bool(h) and kernel32.WaitForSingleObject(h, 0) == 0


def signal_running_instance(name=SHOW_EVENT) -> bool:
    h = kernel32.OpenEventW(0x0002, False, name)  # EVENT_MODIFY_STATE
    if not h:
        return False
    kernel32.SetEvent(h)
    kernel32.CloseHandle(h)
    return True


def tap_dummy_key():
    user32.keybd_event(VK_DUMMY, 0, 0, 0)
    user32.keybd_event(VK_DUMMY, 0, KEYEVENTF_KEYUP, 0)


_MODS = {"ctrl": (0x11,), "shift": (0x10,), "alt": (0x12,), "windows": (0x5B, 0x5C)}


def modifiers_down() -> bool:
    return any(user32.GetAsyncKeyState(vk) & 0x8000 for vks in _MODS.values() for vk in vks)


def wait_modifiers_released(timeout=2.0):
    end = time.time() + timeout
    while modifiers_down() and time.time() < end:
        time.sleep(0.02)


def send_ctrl_v():
    VK_CONTROL, VK_V = 0x11, 0x56
    user32.keybd_event(VK_CONTROL, 0, 0, 0)
    user32.keybd_event(VK_V, 0, 0, 0)
    user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
    user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
