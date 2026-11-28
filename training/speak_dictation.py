"""Turn the written "spoken" requests into audio with many different voices (Kokoro text-to-speech).

28 English voices (American and British, male and female) at different speeds. Four voices are kept
ONLY for testing, so the test measures voices the model never heard in training.

    python -m training.speak_dictation --pairs data/dictation/pairs.jsonl --out data/dictation
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

from stevox.pipeline import SR, _resample

VOICES = {
    "a": ["af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river",
          "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
          "am_puck"],
    "b": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis"],
}
TEST_VOICES = {"af_sky", "am_echo", "bf_lily", "bm_fable"}
MAX_S = 27.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=Path("data/dictation/pairs.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/dictation"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", default="0/1", help="i/n: speak every n-th request, starting at i")
    a = ap.parse_args()
    shard, nshard = map(int, a.shard.split("/"))
    import torch
    from kokoro import KPipeline

    torch.backends.cudnn.enabled = False  # ROCm: MIOpen kernel builds fail for Kokoro's LSTM; plain kernels work

    pipes = {lang: KPipeline(lang_code=lang, device=a.device, repo_id="hexgrad/Kokoro-82M") for lang in VOICES}
    rng = random.Random(0)
    (a.out / "audio").mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
    rows = {"train": [], "test": []}
    for i, p in enumerate(pairs):
        p["spoken"] = " ".join(p["spoken"].replace("`", "").replace("*", "").split())  # nobody says markdown out loud
        split = p["split"]
        rng = random.Random(i)  # voice choice depends only on the request, not on the shard
        lang = rng.choice(["a", "a", "b"])
        pool = [v for v in VOICES[lang] if (v in TEST_VOICES) == (split == "test")]
        voice, speed = rng.choice(pool), rng.uniform(0.85, 1.2)
        if i % nshard != shard:
            continue
        try:
            chunks = [np.asarray(r.audio, dtype=np.float32) for r in pipes[lang](p["spoken"], voice=voice, speed=speed)]
        except Exception as e:
            print(f"skip {i}: {e}", flush=True)
            continue
        if not chunks:
            continue
        x = _resample(np.concatenate(chunks), 24000, SR)
        if len(x) / SR > MAX_S:
            continue
        path = a.out / "audio" / f"d{i:06d}_{voice}.flac"
        sf.write(path, x, SR)
        rows[split].append(dict(p, audio=str(path), voice=voice, seconds=round(len(x) / SR, 2)))
        if i % 500 == 0:
            print(f"spoken {i}/{len(pairs)}", flush=True)
    for split, r in rows.items():
        name = f"{split}.jsonl" if nshard == 1 else f"{split}.part{shard}.jsonl"
        with open(a.out / name, "w", encoding="utf-8") as f:
            for x in r:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"train {len(rows['train'])} clips, test {len(rows['test'])} clips "
          f"({sum(x['seconds'] for x in rows['train']) / 3600:.1f} h)", flush=True)


if __name__ == "__main__":
    main()
