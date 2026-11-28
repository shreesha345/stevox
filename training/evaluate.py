"""Measure the model on clips it never trained on, at every volume level (whisper to loud).

Scores (lower WER is better, everything else higher is better):
  * WER          - word error rate of the transcript: share of words wrong, missing or extra
  * chrF         - how close the instruction is to the reference instruction (0-100)
  * code names   - share of `identifiers` from the reference that appear in the instruction
  * numbers      - share of numbers from the reference that appear in the instruction
  * filler words - filler words left in the instruction (um, like, basically...) per 100 instructions

    python -m training.evaluate --model models/gemma-4-E2B-it --out runs/stevox/eval_base.json
    python -m training.evaluate --model models/gemma-4-E2B-it --adapter runs/stevox/best --out runs/stevox/eval_tuned.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import zlib
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import sacrebleu
import torch
from transformers import AutoProcessor

from .augment import EVAL_CONDITIONS, app_input
from .dataset import Prompter, Row, collate, encode, load_audio16, load_rows, ste_verbs
from .train import load_model

FILLERS = re.compile(r"\b(um+|uh+|like|basically|you know|kind of|sort of|i mean|actually|so yeah)\b", re.I)
IDENT = re.compile(r"`([^`]+)`")
NUM = re.compile(r"\d+(?:\.\d+)?")


def norm(t: str) -> str:
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return " ".join(t.split())


def pick_eval_rows(speech, dictation, n_speech, n_dict, seed=0):
    rng = random.Random(seed)
    rows = load_rows(speech, dictation, "test")
    by = defaultdict(list)
    for r in rows:
        by[(r.group, r.task)].append(r)
    sp = by[("speech", "transcript")]
    rng.shuffle(sp)
    dic_audio = sorted({r.audio for r in by[("dictation", "transcript")]})
    rng.shuffle(dic_audio)
    keep = set(dic_audio[:n_dict])
    out = sp[:n_speech] + [r for r in by[("dictation", "transcript")] + by[("dictation", "instruction")] if r.audio in keep]
    return out


@torch.inference_mode()
def run(model, proc, rows: list[Row], cond: str, prompter, batch=24, max_new=160):
    pad = proc.tokenizer.pad_token_id
    outs = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        items = []
        for j, r in enumerate(chunk):
            nrng = np.random.default_rng(zlib.crc32(f'{cond}|{r.audio}'.encode()))   # same audio for both models
            audio = app_input(load_audio16(r.audio), cond, nrng)
            system, instr = prompter.system_for(r, random.Random(0)) if r.task == "transcript" else \
                (prompter.app_system, prompter.app_instruction)
            items.append(encode(proc, r, audio, system, instr, with_answer=False))
        b = collate(items, pad, left=True)
        b = {k: v.cuda() for k, v in b.items()}
        b["input_features"] = b["input_features"].to(torch.bfloat16)
        g = model.generate(**b, max_new_tokens=max_new, do_sample=False)
        outs += [t.strip() for t in proc.tokenizer.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)]
    return outs


def score(rows, preds):
    res = {}
    tr = [(r, p) for r, p in zip(rows, preds) if r.task == "transcript"]
    for group in ("speech", "dictation"):
        g = [(norm(r.target), norm(p)) for r, p in tr if r.group == group]
        g = [(a, b) for a, b in g if a]
        if g:
            res[f"{group}_wer"] = round(100 * jiwer.wer([a for a, _ in g], [b for _, b in g]), 2)
    ins = [(r, p) for r, p in zip(rows, preds) if r.task == "instruction"]
    if ins:
        res["instr_chrf"] = round(sacrebleu.corpus_chrf([p for _, p in ins], [[r.target for r, _ in ins]]).score, 2)
        ids = [(set(x.lower() for x in IDENT.findall(r.target)), p.lower()) for r, p in ins]
        tot = sum(len(s) for s, _ in ids)
        res["instr_code_names"] = round(100 * sum(sum(x in p for x in s) for s, p in ids) / max(tot, 1), 2)
        nums = [(set(NUM.findall(r.target)), set(NUM.findall(p))) for r, p in ins]
        tot = sum(len(s) for s, _ in nums)
        res["instr_numbers"] = round(100 * sum(len(s & q) for s, q in nums) / max(tot, 1), 2)
        res["instr_fillers_per_100"] = round(100 * sum(len(FILLERS.findall(p)) for _, p in ins) / len(ins), 2)
        res["instr_len_ratio"] = round(sum(len(p.split()) for _, p in ins) / max(1, sum(len(r.target.split()) for r, _ in ins)), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gemma-4-E2B-it")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--speech", default="data/speech")
    ap.add_argument("--dictation", default="data/dictation")
    ap.add_argument("--n-speech", type=int, default=240)
    ap.add_argument("--n-dict", type=int, default=150)
    ap.add_argument("--conditions", default=",".join(EVAL_CONDITIONS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=12, help="example outputs to keep in the report")
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.model)
    model = load_model(a.model)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    prompter = Prompter(ste_verbs())
    from stevox.pipeline import DEFAULT_VOCAB, INSTRUCTION, build_system_prompt
    prompter.app_system, prompter.app_instruction = build_system_prompt(DEFAULT_VOCAB, prompter.verbs or None), INSTRUCTION
    rows = pick_eval_rows(a.speech, a.dictation, a.n_speech, a.n_dict)
    report = {"model": a.model, "adapter": a.adapter, "rows": len(rows), "conditions": {}, "samples": []}
    t0 = time.time()
    for cond in a.conditions.split(","):
        preds = run(model, proc, rows, cond, prompter)
        report["conditions"][cond] = score(rows, preds)
        print(cond, report["conditions"][cond], f"({time.time() - t0:.0f}s)", flush=True)
        if cond in ("clean", "whisper"):
            for r, p in list(zip(rows, preds))[-a.samples:]:
                report["samples"].append({"condition": cond, "task": r.task, "reference": r.target, "output": p})
    keys = sorted({k for v in report["conditions"].values() for k in v})
    report["average"] = {k: round(float(np.mean([v[k] for v in report["conditions"].values() if k in v])), 2) for k in keys}
    print("average", report["average"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
