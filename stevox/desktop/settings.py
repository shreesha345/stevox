"""User settings (JSON in %APPDATA%\\stevox)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields

from .paths import SETTINGS


@dataclass
class Settings:
    hotkey: str = "ctrl+windows"      # hold to talk; + space while holding = hands-free; Esc cancels
    mic_device: str = ""              # "" = system default
    keep_mic_open: bool = True        # 0.5 s pre-roll so the first word is never clipped
    auto_paste: bool = True
    use_ste_dictionary: bool = True
    sounds: bool = True
    show_idle_pill: bool = True
    start_with_windows: bool = False
    save_transcript: bool = True
    use_finetuned: bool = True        # the stevox fine-tuned model (better with whispers), when downloaded
    min_hold_ms: int = 300            # shorter taps are ignored (accidental presses)

    @classmethod
    def load(cls) -> "Settings":
        try:
            raw = json.loads(SETTINGS.read_text(encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in raw.items() if k in known})
        except Exception:
            return cls()

    def save(self):
        SETTINGS.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
