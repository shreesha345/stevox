"""Download the stevox fine-tuned model (int4, ~2 GB) for local use.

It only holds the fine-tuned int4 weights: the big embedding tables are read from the original
models/gemma-4-E2B-it (setup.bat downloads it), because fine-tuning does not change them.

    .venv\Scripts\python tools/get_model.py
"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "Shreesha/stevox-gemma4-e2b"


def main():
    if not (ROOT / "models" / "gemma-4-E2B-it" / "model.safetensors").exists():
        sys.exit("Run setup.bat first: the original model is needed for its embeddings.")
    tmp = ROOT / "models" / ".stevox-download"
    snapshot_download(REPO, allow_patterns=["int4/*"], local_dir=tmp)
    out = ROOT / "models" / "stevox-gemma4-e2b"
    out.mkdir(parents=True, exist_ok=True)
    for f in (tmp / "int4").iterdir():
        shutil.move(str(f), out / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Done: {out}. In stevox, Settings -> 'Use the fine-tuned model' (on by default).")


if __name__ == "__main__":
    main()
