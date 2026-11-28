"""Make the int4 package of the fine-tuned model (for running locally with stevox), check it, and upload it.

Works on the training server (AMD/ROCm, no stevox CUDA kernels) and on a local NVIDIA PC. Packing weights to
int4 is plain PyTorch; only *running* the packed model normally needs the stevox kernels, so for the check this
script swaps in plain-PyTorch versions of them when they are not available.

The package holds the int4 weights + config/tokenizer only. The big embedding tables are read from the original
Gemma 4 E2B (stevox's setup downloads it), because fine-tuning does not change them: this script checks that.

    python tools/build_int4.py --merged runs/stevox/merged --out runs/stevox/int4 --check 40 --upload
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO = "Shreesha/stevox-gemma4-e2b"
KEEP = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json",
        "preprocessor_config.json", "special_tokens_map.json", "chat_template.jinja", "chat_template.json")


def kernels_available() -> bool:
    import torch
    import os
    if os.environ.get("STEVOX_PORTABLE") or torch.version.hip or not torch.cuda.is_available():
        return False
    try:
        from stevox.runtime.kernels import ext
        ext()
        return True
    except Exception:
        return False


def torch_dequant(qweight, sz, out_features, in_features):
    """Plain-PyTorch twin of the CUDA dequant kernel (same packing as quant.quantize_w4)."""
    import torch
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int64)
    q = ((qweight.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & 15          # [N, K/8, 8]
    q = q.view(out_features, in_features // 64, 64).float()
    scale, lo = sz[..., 0:1].float(), sz[..., 1:2].float()
    return (q * scale + lo).view(out_features, in_features).to(torch.bfloat16)


def use_portable_kernels(orig_norm, orig_mlp):
    """Run the int4 model without the stevox CUDA kernels (slow but exact enough for a check)."""
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as mg
    from stevox.runtime.quant import W4Linear
    mg.Gemma4RMSNorm.forward = orig_norm
    mg.Gemma4TextMLP.forward = orig_mlp

    def forward(self, x):
        return torch.nn.functional.linear(x.to(torch.bfloat16),
                                          torch_dequant(self.qweight, self.sz, self.out_features, self.in_features))
    W4Linear.forward = forward


def check(engine, n, out_dir):
    """Transcribe held-out clips (normal and whisper) with the int4 package; report word error rate."""
    import numpy as np
    import jiwer
    import zlib
    from training.augment import app_input
    from training.dataset import load_audio16
    from training.evaluate import norm, pick_eval_rows
    from stevox.pipeline import RAW_INSTRUCTION, RAW_SYSTEM
    if not Path("data/speech/test.jsonl").exists():   # local PC: just show the app's eval clips
        import soundfile as sf
        for w in sorted((ROOT / "eval" / "audio").glob("*.wav"))[:n]:
            x, _ = sf.read(w, dtype="float32")
            print(w.name, "->", engine.generate(x, RAW_SYSTEM, RAW_INSTRUCTION, 160)[0][:150], flush=True)
        return {}
    rows = [r for r in pick_eval_rows("data/speech", "data/dictation", n, 0) if r.task == "transcript"][:n]
    res = {}
    for cond in ("clean", "whisper"):
        refs, hyps = [], []
        for r in rows:
            rng = np.random.default_rng(zlib.crc32(f"{cond}|{r.audio}".encode()))
            text, _ = engine.generate(app_input(load_audio16(r.audio), cond, rng), RAW_SYSTEM, RAW_INSTRUCTION, 160)
            refs.append(norm(r.target)); hyps.append(norm(text))
        res[f"{cond}_wer"] = round(100 * jiwer.wer(refs, hyps), 2)
        print(cond, res[f"{cond}_wer"], "| e.g.", hyps[0][:100], flush=True)
    res["clips"] = len(rows)
    (out_dir / "int4_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, default=ROOT / "runs" / "stevox" / "merged")
    ap.add_argument("--base", type=Path, default=ROOT / "models" / "gemma-4-E2B-it")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "stevox" / "int4")
    ap.add_argument("--check", type=int, default=40, help="held-out clips to test (0 = skip)")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    import torch
    from safetensors import safe_open
    from transformers.models.gemma4 import modeling_gemma4 as mg

    base_st, merged_st = a.base / "model.safetensors", a.merged / "model.safetensors"
    with safe_open(str(base_st), "pt") as fb, safe_open(str(merged_st), "pt") as fm:
        for k in [k for k in fb.keys() if "embed_tokens" in k]:
            assert torch.equal(fb.get_tensor(k), fm.get_tensor(k)), f"embedding changed: {k}"
    print("embeddings identical to the original model: the package can reuse them", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    for f in KEEP:
        if (a.merged / f).exists():
            shutil.copy(a.merged / f, a.out / f)
    orig_norm, orig_mlp = mg.Gemma4RMSNorm.forward, mg.Gemma4TextMLP.forward
    from stevox.runtime.engine import Engine
    cache = a.out / "stevox-w4.safetensors"
    cache.unlink(missing_ok=True)
    eng = Engine(a.merged, cache=cache, fast=False)          # writes the int4 file (plain PyTorch)
    del eng
    torch.cuda.empty_cache()
    print(f"int4 weights: {cache.stat().st_size / 2**30:.2f} GB", flush=True)

    if a.check:
        portable = not kernels_available()
        if portable:
            print("stevox CUDA kernels not available here: checking with plain-PyTorch kernels", flush=True)
            use_portable_kernels(orig_norm, orig_mlp)
        eng = Engine(a.out, embeddings=base_st, fast=not portable)   # load exactly like the app does
        if portable:
            use_portable_kernels(orig_norm, orig_mlp)                # Engine() re-patched the classes
        res = check(eng, a.check, a.out)
        print("int4 check:", res, flush=True)
        del eng

    if a.upload:
        import os
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.upload_folder(folder_path=str(a.out), repo_id=REPO, path_in_repo="int4",
                          commit_message="int4 package for running locally with stevox (RTX 4060, 8 GB)")
        print(f"uploaded to {REPO}/int4", flush=True)


if __name__ == "__main__":
    main()
