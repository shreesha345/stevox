"""Download real English speech with correct transcripts (capital letters and punctuation kept).

Sources (all free to use, all real human recordings with human-checked transcripts):
  * LibriTTS-R   - people reading books, many speakers, studio quality             (CC BY 4.0)
  * VoxPopuli    - European Parliament speeches, many accents, spontaneous          (CC0)
  * Common Voice - volunteers on their own laptop/phone mics, very many accents     (CC0)
  * AMI          - real meetings, unscripted talk with "um"s and restarts           (CC BY 4.0)
Test clips come from speakers that never appear in training.

    python -m training.prepare_speech --out data/speech --train 30000 --test 300
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

from stevox.pipeline import SR, _resample

SOURCES = {
    # name: (dataset, config, train splits, test split, text column)
    "libritts_r": ("mythicinfinity/libritts_r", "clean", ["train.clean.360", "train.clean.100"], "test.clean", "text_normalized"),
    "voxpopuli": ("facebook/voxpopuli", "en", ["train"], "test", "raw_text"),
    "voxpopuli_accented": ("facebook/voxpopuli", "en_accented", [], "test", "raw_text"),
    "common_voice": ("fixie-ai/common_voice_17_0", "en", ["train"], "test", "sentence"),
    "ami": ("edinburghcstr/ami", "ihm", ["train"], "test", "text"),
}
SHARE = {"libritts_r": 0.6, "voxpopuli": 0.4}


def fix_text(src, t):
    """AMI transcripts are ALL CAPS without punctuation: make them normal sentence case."""
    if src != "ami":
        return t
    t = re.sub(r"\b([A-Z])\. (?=[A-Z]\.)", r"\1", t)          # "S. S. H." -> "SSH."
    t = re.sub(r"\b([A-Z]{2,})\.(?=\s|$)", r"\1", t)          # "SSH. and" -> "SSH and"
    t = re.sub(r"\b([A-Z])\.(?=\s|$)", r"\1", t)
    t = t.lower()
    t = re.sub(r"\bi\b", "I", t)
    t = re.sub(r"\b(ssh|url|api|pc|tv|ok)\b", lambda m: m.group(1).upper(), t)
    return t[:1].upper() + t[1:] + ("." if t and t[-1] not in ".?!" else "")


def decode(audio: dict) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return _resample(x, sr, SR) if sr != SR else x


STOP_AT = float("inf")  # unix time: stop downloading (keep what we have)


def take(src, split, n, out_dir: Path, tag, min_s=1.5, max_s=25.0, skip_speakers=frozenset()):
    ds_name, cfg, _, _, col = SOURCES[src]
    ds = load_dataset(ds_name, cfg, split=split, streaming=True).cast_column("audio", Audio(decode=False))
    ds = ds.shuffle(seed=0, buffer_size=2000)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def work(r):
        text = fix_text(src, (r.get(col) or "").strip())
        speaker = str(r.get("speaker_id") or r.get("client_id"))
        if not text or speaker in skip_speakers or (r.get("down_votes") or 0) > (r.get("up_votes") or 0):
            return None
        x = decode(r["audio"])
        if not (min_s <= len(x) / SR <= max_s):
            return None
        uid = f"{src}_{r.get('id') or r.get('audio_id') or os.path.basename(str(r.get('path')))}".replace("/", "_")
        path = out_dir / f"{uid}.flac"
        sf.write(path, x, SR)
        return {"audio": str(path), "text": text, "source": src, "speaker": speaker,
                "seconds": round(len(x) / SR, 2), "split": tag}

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as pool:
        batch = []
        for r in ds:
            batch.append(r)
            if len(batch) >= 256:
                rows += [x for x in pool.map(work, batch) if x]
                batch = []
                print(f"  {src}/{split}: {len(rows)}/{n}", flush=True)
                if len(rows) >= n or time.time() > STOP_AT:
                    break
        if batch and len(rows) < n:
            rows += [x for x in pool.map(work, batch) if x]
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/speech"))
    ap.add_argument("--train", type=int, default=30000)
    ap.add_argument("--test", type=int, default=300, help="clips per test set")
    ap.add_argument("--minutes", type=float, default=0, help="stop downloading training clips after this long")
    ap.add_argument("--sources", default="", help="e.g. common_voice=0.75,ami=0.25 (default: LibriTTS-R + VoxPopuli)")
    a = ap.parse_args()
    global SHARE
    if a.sources:
        SHARE = {k: float(v) for k, v in (x.split("=") for x in a.sources.split(","))}
    global STOP_AT
    test, train = [], []
    for src in (list(SHARE) + ["voxpopuli_accented"]) if not a.sources else list(SHARE):
        try:
            test += take(src, SOURCES[src][3], a.test, a.out / "test", "test")
        except Exception as e:
            print(f"test set {src} skipped: {e}", flush=True)
    test_speakers = frozenset(r["speaker"] for r in test)
    if a.minutes:
        STOP_AT = time.time() + a.minutes * 60

    def one_source(src, share):
        got_all, n = [], int(a.train * share)
        for split in SOURCES[src][2]:
            if n <= 0 or time.time() > STOP_AT:
                break
            try:
                got = take(src, split, n, a.out / "train", "train", skip_speakers=test_speakers)
                got_all += got
                n -= len(got)
            except Exception as e:
                print(f"train {src}/{split} skipped: {e}", flush=True)
        return got_all

    with ThreadPoolExecutor(max_workers=len(SHARE)) as pool:  # both sources download at the same time
        for got in pool.map(lambda kv: one_source(*kv), SHARE.items()):
            train += got
    for name, rows in (("train", train), ("test", test)):
        with open(a.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["seconds"] for r in train) / 3600
    print(f"train: {len(train)} clips, {hours:.1f} h | test: {len(test)} clips "
          f"({', '.join(sorted({r['source'] for r in test}))})", flush=True)
    if len(train) < min(1000, a.train // 2):
        raise SystemExit("too little speech data")


if __name__ == "__main__":
    main()
