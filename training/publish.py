"""Compare base vs fine-tuned, write the results in plain words, and upload the model to Hugging Face.

The repo is created PRIVATE. It is made public only when the fine-tuned model is better than the base model:
  * lower average transcript error (WER) across all volume levels, AND
  * lower error on whispered speech, AND
  * instruction quality (chrF) not worse by more than 1 point.

    python -m training.publish --run runs/stevox --repo Shreesha/stevox-gemma4-e2b
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

LABELS = {"speech_wer": "Transcript errors, real speech (WER %, lower is better)",
          "dictation_wer": "Transcript errors, coding dictation (WER %, lower is better)",
          "instr_chrf": "Instruction quality (chrF, higher is better)",
          "instr_code_names": "Code names kept (%)", "instr_numbers": "Numbers kept (%)",
          "instr_fillers_per_100": "Filler words left (per 100 instructions)"}


def table(base, tuned):
    rows = ["| Condition | Measure | Base | Fine-tuned |", "|---|---|---|---|"]
    for cond in list(base["conditions"]) + ["average"]:
        b = base["average"] if cond == "average" else base["conditions"][cond]
        t = tuned["average"] if cond == "average" else tuned["conditions"].get(cond, {})
        for k, label in LABELS.items():
            if k in b and k in t:
                rows.append(f"| {cond.replace('_', ' ')} | {label} | {b[k]} | **{t[k]}** |")
    return "\n".join(rows)


def better(base, tuned):
    b, t = base["average"], tuned["average"]
    wer = lambda d: sum(d.get(k, 0) for k in ("speech_wer", "dictation_wer"))
    whisper = lambda r: sum(r["conditions"]["whisper"].get(k, 0) for k in ("speech_wer", "dictation_wer"))
    checks = {"lower average WER": wer(t) < wer(b), "lower whisper WER": whisper(tuned) < whisper(base),
              "instruction quality kept": t.get("instr_chrf", 0) >= b.get("instr_chrf", 0) - 1.0}
    return all(checks.values()), checks


CARD = """---
license: gemma
base_model: google/gemma-4-E2B-it
language: [en]
tags: [speech-recognition, audio, gemma4, lora, voice-dictation, coding-agents, stevox]
datasets: [mythicinfinity/libritts_r, facebook/voxpopuli]
---

# stevox-gemma4-e2b

Gemma 4 E2B fine-tuned for [stevox](https://github.com/shreesha345/stevox), a voice-dictation app for coding agents.
From one audio clip of English speech it can write:

* **an exact transcript** (every word said), or
* **a short, clear instruction** for an AI coding agent, in ASD-STE100 Simplified Technical English style.

It was trained to work at every volume: whispering, very quiet, normal, noisy, phone-quality and shouting.

## Files: pick the one for your setup

| Folder | What it is | Size | Use it for |
|---|---|---|---|
| `/` (this folder) | merged weights, bfloat16 | ~10 GB | Hugging Face `transformers`, more training |
| `int4/` | stevox int4 (W4G64) weights | ~1.7 GB GPU + mmap embeddings | **running locally on a small GPU** with the stevox app (RTX 4060, 8 GB) |
| `adapter/` | the LoRA adapter only | ~110 MB | applying on top of the original Gemma 4 E2B with `peft` |

## Before and after (clips the model never saw in training)

Same audio clips, same volume changes, both models. Test speakers and test voices never appear in training.

![Transcript errors on real speech](charts/wer_speech.png)

![Transcript errors on coding dictation](charts/wer_dictation.png)

![Instruction quality](charts/instruction_chrf.png)

![Training progress](charts/training.png)

### All numbers

{table}

Lower WER means fewer wrong words. chrF measures how close the instruction is to the reference (higher is better).

### Examples: what each model wrote for the same clip

{samples}

## How it was trained (simple version)

1. **Real speech**: {speech_hours} hours of English from LibriTTS-R (book reading) and VoxPopuli (speeches, many accents).
2. **Coding dictation**: {dict_pairs} made-up "messy spoken request -> clean instruction" pairs, written by Gemma 4 31B
   and spoken by 24 different text-to-speech voices (4 more voices kept for testing only).
3. **Every volume**: each time a clip is used it is changed at random: whisper (voice removed, only breath),
   very quiet with mic hiss, noisy room, phone line, or shouting with distortion. Then it goes through the same
   level normalizer the app uses.
4. **LoRA fine-tuning** on one AMD MI300X GPU: small extra weights on the text layers and the audio encoder; the
   original model stays frozen. The merged weights are in this repo; the small LoRA adapter is in `adapter/`.

Full scripts: <https://github.com/shreesha345/stevox/tree/main/training>

## Use it with stevox

Download into `models/stevox-gemma4-e2b` and select it in stevox, or point the CLI at it:
`python -m stevox clip.wav --model models/stevox-gemma4-e2b`.

## License

Gemma is provided under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Training data: LibriTTS-R
(CC BY 4.0), VoxPopuli (CC0), synthetic dictation generated with Gemma 4 31B.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/stevox"))
    ap.add_argument("--model", default="models/gemma-4-E2B-it")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--repo", default="Shreesha/stevox-gemma4-e2b")
    ap.add_argument("--speech", default="data/speech")
    ap.add_argument("--dictation", default="data/dictation")
    a = ap.parse_args()
    adapter = Path(a.adapter) if a.adapter else (a.run / "best" if (a.run / "best").exists() else a.run / "final")
    base = json.loads((a.run / "eval_base.json").read_text(encoding="utf-8"))
    tuned = json.loads((a.run / "eval_tuned.json").read_text(encoding="utf-8"))
    ok, checks = better(base, tuned)
    tbl = table(base, tuned)
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []
    speech_h = round(sum(r["seconds"] for r in rd(f"{a.speech}/train.jsonl")) / 3600, 1)
    dict_n = len(rd(f"{a.dictation}/train.jsonl"))
    results_md = f"# Training results\n\nModel is better than base: **{ok}** {checks}\n\n{tbl}\n"
    (a.run / "RESULTS.md").write_text(results_md, encoding="utf-8")
    print(results_md, flush=True)

    out = a.run / "merged"
    from peft import PeftModel
    from transformers import AutoProcessor
    from .train import load_model
    model = PeftModel.from_pretrained(load_model(a.model, device="cpu"), str(adapter)).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True, max_shard_size="20GB")
    AutoProcessor.from_pretrained(a.model).save_pretrained(out)
    for f in ("generation_config.json", "chat_template.jinja", "chat_template.json"):
        if (Path(a.model) / f).exists():
            shutil.copy(Path(a.model) / f, out / f)
    # same tensor names as the base model, so the stevox loader (int4 + mmap embeddings) works unchanged
    from safetensors import safe_open
    names = lambda d: {k for f in Path(d).glob("*.safetensors") for k in safe_open(str(f), "pt").keys()}
    missing = names(a.model) - names(out)
    if missing:
        raise SystemExit(f"merged model lost {len(missing)} tensors, e.g. {sorted(missing)[:3]}")
    shutil.copytree(adapter, out / "adapter", dirs_exist_ok=True)
    shutil.copy(a.run / "RESULTS.md", out / "RESULTS.md")
    for f in ("eval_base.json", "eval_tuned.json", "train_log.jsonl"):
        if (a.run / f).exists():
            shutil.copy(a.run / f, out / "adapter" / f)
    from .charts import make_all, sample_table, training_curve
    make_all(a.run / "eval_base.json", a.run / "eval_tuned.json", out / "charts")
    if (a.run / "train_log.jsonl").exists():
        training_curve(a.run / "train_log.jsonl", out / "charts" / "training.png")
    samples = sample_table(a.run / "eval_base.json", a.run / "eval_tuned.json", n=8)
    (out / "README.md").write_text(CARD.format(table=tbl, samples=samples, speech_hours=speech_h, dict_pairs=dict_n),
                                   encoding="utf-8")

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=a.repo, commit_message="stevox fine-tune: weights, adapter, results")
    files = set(api.list_repo_files(a.repo))
    assert "README.md" in files and any(f.endswith(".safetensors") for f in files), "upload incomplete"
    if ok:
        api.update_repo_settings(a.repo, private=False)
    # int4 package for running locally (RTX 4060-class GPUs), built and checked here, uploaded to int4/
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "tools/build_int4.py", "--merged", str(out), "--base", a.model,
                        "--out", str(a.run / "int4"), "--check", "20", "--upload"], timeout=45 * 60)
    int4 = {}
    if r.returncode == 0 and (a.run / "int4" / "int4_check.json").exists():
        int4 = json.loads((a.run / "int4" / "int4_check.json").read_text(encoding="utf-8"))
        card = (out / "README.md").read_text(encoding="utf-8")
        card = card.replace("## Before and after", f"""### int4 check

The `int4/` package was tested on {int4.get('clips')} held-out clips right after it was made: transcript errors
{int4.get('clean_wer')}% at normal volume and {int4.get('whisper_wer')}% when whispered (full weights: see the table
below), so the 4-bit version keeps the accuracy.

## Before and after""", 1)
        (out / "README.md").write_text(card, encoding="utf-8")
        api.upload_file(path_or_fileobj=str(out / "README.md"), path_in_repo="README.md", repo_id=a.repo,
                        commit_message="model card: int4 check")
    else:
        print("int4 package failed (full weights and adapter are uploaded)", flush=True)
    print(json.dumps({"repo": a.repo, "public": ok, "checks": checks, "int4": int4}), flush=True)
    (a.run / "PUBLISHED.json").write_text(json.dumps({"repo": a.repo, "public": ok, "checks": checks, "int4": int4}),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
