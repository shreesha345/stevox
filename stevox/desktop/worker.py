"""Engine worker: owns the model on ONE thread (CUDA graph captured and replayed on the same thread)."""
from __future__ import annotations

import time
import traceback

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from . import paths


class Worker(QObject):
    ready = Signal(str)          # status text
    failed = Signal(str)
    result = Signal(object)      # dict
    transcript = Signal(object)  # {"ts": ..., "transcript": ...}, sent after the result

    def __init__(self, use_dict: bool):
        super().__init__()
        self.use_dict = use_dict
        self.conv = None
        self.engine = None
        self.model_dir = paths.MODEL_DIR

    @Slot()
    def load(self):
        try:
            t = time.time()
            from ..runtime.engine import Engine
            self.engine = Engine(self.model_dir)
            self._make_converter()
            # warm-up: allocator pools, cuBLAS handles, audio encoder
            sr = 16000
            tone = (np.sin(np.arange(sr) / 7) * 0.2).astype(np.float32)
            self.conv(tone)
            tuned = " · fine-tuned" if self.model_dir != paths.MODEL_DIR else ""
            self.ready.emit(f"Ready ({time.time() - t:.0f}s){tuned}")
        except Exception:
            self.failed.emit(traceback.format_exc())

    def _make_converter(self):
        from ..pipeline import Converter
        d = paths.STE_DICT if (self.use_dict and paths.STE_DICT.exists()) else None
        self.conv = Converter(self.engine, d, paths.VOCAB)

    @Slot(str)
    def switch_model(self, model_dir: str):
        """Load another model folder (original or fine-tuned) on this same thread."""
        import gc
        import torch
        self.engine = self.conv = None
        gc.collect()
        torch.cuda.empty_cache()
        self.model_dir = type(paths.MODEL_DIR)(model_dir)
        self.load()

    @Slot(bool)
    def reconfigure(self, use_dict: bool):
        self.use_dict = use_dict
        if self.engine is not None:
            self._make_converter()

    @Slot(object)
    def convert(self, job: dict):
        try:
            t = time.time()
            r = self.conv(job["audio"])
            tok = self.engine.tok
            job.update(text=r.text, raw=r.raw_model, unapproved=r.unapproved,
                       latency=time.time() - t, out_tokens=len(tok(r.text)["input_ids"]) if r.text else 0)
            job.pop("audio", None)
            self.result.emit(job)
            if job.get("want_transcript") and r.text:
                self.transcript.emit({"ts": job["ts"], "transcript": self.conv.transcribe_last()})
        except Exception:
            job.pop("audio", None)
            job.update(text="", error=traceback.format_exc())
            self.result.emit(job)
