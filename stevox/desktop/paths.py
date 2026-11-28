"""Absolute paths (the app is started from shortcuts / the Run key with an arbitrary working directory)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "gemma-4-E2B-it"
TUNED_DIR = ROOT / "models" / "stevox-gemma4-e2b"      # fine-tuned, int4 (python tools/get_model.py)


def model_dir(use_finetuned: bool):
    """The fine-tuned model when it is downloaded and wanted, else the original."""
    if use_finetuned and (TUNED_DIR / "stevox-w4.safetensors").exists():
        return TUNED_DIR
    return MODEL_DIR
STE_DICT = ROOT / "ste_dictionary.csv"
VOCAB = ROOT / "vocab.txt"
DATA = Path(os.environ.get("APPDATA", str(Path.home()))) / "stevox"
DATA.mkdir(parents=True, exist_ok=True)
SETTINGS = DATA / "settings.json"
HISTORY = DATA / "history.jsonl"
LOG = DATA / "stevox.log"
STATE = DATA / "state.txt"   # current app state, for scripts/tests
