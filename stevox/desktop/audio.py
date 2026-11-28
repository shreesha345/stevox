"""Microphone capture with pre-roll and a live level meter.

The input stream can stay open (default) so audio from ~150 ms before the hotkey press is kept:
push-to-talk users start speaking immediately and would otherwise lose the first word to stream
start-up latency (~270 ms measured on this laptop).
"""
from __future__ import annotations

import collections
import threading
import time

import numpy as np

SR = 16000
PREROLL_S = 0.15
RING_S = 0.5


class Recorder:
    def __init__(self, device: str = "", keep_open: bool = True, fake_file: str | None = None):
        self.device = device or None
        self.keep_open = keep_open
        self.fake = None
        if fake_file:
            import soundfile as sf
            from ..pipeline import _resample
            x, sr = sf.read(fake_file, dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(1)
            self.fake = _resample(x, sr, SR) if sr != SR else x
        self.level = 0.0                     # 0..1, read by the overlay at ~30 fps
        self.rate = SR
        self._lock = threading.Lock()
        self._ring = collections.deque()
        self._ring_len = 0
        self._rec: list[np.ndarray] | None = None
        self._stream = None
        self._t0 = 0.0
        if keep_open and self.fake is None:
            self._open()

    # ------------------------------------------------------------------ stream
    def _open(self):
        import sounddevice as sd
        dev = self.device
        try:
            self.rate = SR
            self._stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=dev,
                                          blocksize=320, callback=self._cb)
        except Exception:
            self.rate = int(sd.query_devices(dev, kind="input")["default_samplerate"])
            self._stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32", device=dev,
                                          blocksize=self.rate // 50, callback=self._cb)
        self._stream.start()

    def _close(self):
        if self._stream is not None:
            try:
                self._stream.stop(); self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _cb(self, data, frames, t, status):
        block = data[:, 0].copy()
        rms = float(np.sqrt(np.mean(block * block) + 1e-12))
        # perceptual-ish meter: laptop mics are quiet, so use a log scale
        self.level = max(0.0, min(1.0, (20 * np.log10(rms + 1e-9) + 60) / 45))
        with self._lock:
            if self._rec is not None:
                self._rec.append(block)
            self._ring.append(block)
            self._ring_len += len(block)
            while self._ring_len > RING_S * self.rate and self._ring:
                self._ring_len -= len(self._ring.popleft())

    # ------------------------------------------------------------------ API
    def start(self):
        self._t0 = time.time()
        if self.fake is not None:
            threading.Thread(target=self._fake_meter, daemon=True).start()
            self._rec = []
            return
        with self._lock:
            pre = int(PREROLL_S * self.rate)
            ring = np.concatenate(list(self._ring)) if self._ring else np.zeros(0, np.float32)
            self._rec = [ring[-pre:]] if self.keep_open and ring.size else []
        if self._stream is None:
            self._open()

    def stop(self) -> np.ndarray:
        if self.fake is not None:
            self._rec = None
            self.level = 0.0
            return self.fake.copy()
        with self._lock:
            blocks, self._rec = self._rec or [], None
        if not self.keep_open:
            self._close()
        self.level = 0.0
        audio = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
        if self.rate != SR and audio.size:
            from ..pipeline import _resample
            audio = _resample(audio, self.rate, SR)
        return audio

    def cancel(self):
        self.stop()

    def elapsed(self) -> float:
        return time.time() - self._t0

    def _fake_meter(self):
        i = 0
        while self._rec is not None and self.fake is not None:
            seg = self.fake[i:i + 320]
            if seg.size:
                rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                self.level = max(0.0, min(1.0, (20 * np.log10(rms + 1e-9) + 60) / 45))
            i += 320
            time.sleep(0.02)

    def close(self):
        self._close()


def input_devices() -> list[str]:
    import sounddevice as sd
    out = []
    try:
        default_api = sd.query_hostapis(sd.default.hostapi)["name"] if sd.default.hostapi >= 0 else None
    except Exception:
        default_api = None
    for d in sd.query_devices():
        if d["max_input_channels"] > 0:
            api = sd.query_hostapis(d["hostapi"])["name"]
            if default_api is None or api == default_api:
                out.append(d["name"])
    return out
