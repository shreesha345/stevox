"""Absolute paths (the app is started from shortcuts / the Run key with an arbitrary working directory)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "gemma-4-E2B-it"
STE_DICT = ROOT / "ste_dictionary.csv"
VOCAB = ROOT / "vocab.txt"
DATA = Path(os.environ.get("APPDATA", str(Path.home()))) / "stevox"
DATA.mkdir(parents=True, exist_ok=True)
SETTINGS = DATA / "settings.json"
HISTORY = DATA / "history.jsonl"
LOG = DATA / "stevox.log"
STATE = DATA / "state.txt"   # current app state, for scripts/tests
