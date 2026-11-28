"""Make the int4 package of the fine-tuned model and upload it to the int4/ folder of the Hugging Face repo.

Runs on the local PC (needs the stevox CUDA kernels): downloads the merged weights, quantizes them with the same
code the app uses, checks the embeddings are identical to the original model (so the package can reuse them),
runs a test clip, then uploads.

    .venv\Scripts\python tools/build_int4.py [--upload]
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO = "Shreesha/stevox-gemma4-e2b"
KEEP = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "processor_config.json", "preprocessor_config.json", "chat_template.jinja", "chat_template.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    from safetensors import safe_open
    import torch

    merged = ROOT / "models" / "stevox-merged"
    snapshot_download(REPO, local_dir=merged, ignore_patterns=["int4/*", "adapter/*", "charts/*"])
    base = ROOT / "models" / "gemma-4-E2B-it" / "model.safetensors"
    with safe_open(str(base), "pt") as fb, safe_open(str(merged / "model.safetensors"), "pt") as fm:
        for k in [k for k in fb.keys() if "embed_tokens" in k]:
            assert torch.equal(fb.get_tensor(k), fm.get_tensor(k)), f"embedding changed: {k}"
    print("embeddings identical to the original model")

    out = ROOT / "models" / "stevox-gemma4-e2b"
    out.mkdir(parents=True, exist_ok=True)
    from stevox.runtime.engine import Engine
    eng = Engine(merged, cache=out / "stevox-w4.safetensors", fast=False)
    for f in KEEP:
        if (merged / f).exists():
            shutil.copy(merged / f, out / f)
    del eng
    torch.cuda.empty_cache()

    # the package must load on its own (embeddings from the original model)
    import numpy as np
    import soundfile as sf
    from stevox.pipeline import Converter
    eng = Engine(out)
    conv = Converter(eng, None)
    clip = sorted((ROOT / "eval" / "audio").glob("*.wav"))
    if clip:
        x, sr = sf.read(clip[0], dtype="float32")
        print("test clip ->", conv(x).text)
    print(f"package: {out} ({sum(f.stat().st_size for f in out.iterdir()) / 2**30:.2f} GB)")
    if a.upload:
        HfApi().upload_folder(folder_path=str(out), repo_id=REPO, path_in_repo="int4",
                              commit_message="int4 package for running locally with stevox")
        print("uploaded to", REPO, "int4/")


if __name__ == "__main__":
    main()
