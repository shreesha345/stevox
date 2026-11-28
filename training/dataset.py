"""Turn data rows into model inputs, exactly the way the app builds them.

Two tasks, both from the same audio:
  * transcript   - write down every word that was said (prompt: stevox.pipeline RAW_SYSTEM / RAW_INSTRUCTION)
  * instruction  - write the short STE instruction (prompt: build_system_prompt(...) / INSTRUCTION, the app's prompt)
The model is only graded on its answer ("loss mask"): prompt and audio tokens are ignored.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from stevox.pipeline import DEFAULT_VOCAB, INSTRUCTION, RAW_INSTRUCTION, RAW_SYSTEM, build_system_prompt
from stevox.prompts import build_messages

from .augment import app_input, pick_condition


@dataclass
class Row:
    audio: str
    task: str            # "transcript" | "instruction"
    target: str
    group: str           # speech / dictation (for reporting)
    context: str | None = None
    seconds: float = 0.0


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def load_rows(speech: str, dictation: str, split: str) -> list[Row]:
    rows = [Row(r["audio"], "transcript", r["text"], "speech", seconds=r.get("seconds", 0))
            for r in read_jsonl(Path(speech) / f"{split}.jsonl")]
    for r in read_jsonl(Path(dictation) / f"{split}.jsonl"):
        rows.append(Row(r["audio"], "transcript", r["spoken"], "dictation", seconds=r.get("seconds", 0)))
        rows.append(Row(r["audio"], "instruction", r["written"], "dictation", seconds=r.get("seconds", 0)))
    return rows


class LengthGroupedBatches(torch.utils.data.Sampler):
    """Batches of similar length (less padding = less wasted GPU time), in random order, new each epoch."""

    def __init__(self, rows: list[Row], batch: int, seed=0, mega=64):
        # rough length: the instruction prompt adds ~800 tokens, about as much as 27 s of audio
        self.keys = [r.seconds + (27 if r.task == "instruction" else 0) for r in rows]
        self.batch, self.seed, self.mega, self.epoch = batch, seed, mega, 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        idx = list(range(len(self.keys)))
        rng.shuffle(idx)
        batches = []
        step = self.batch * self.mega
        for s in range(0, len(idx), step):
            chunk = sorted(idx[s:s + step], key=self.keys.__getitem__)
            batches += [chunk[i:i + self.batch] for i in range(0, len(chunk) - self.batch + 1, self.batch)]
        rng.shuffle(batches)
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        return len(self.keys) // self.batch


def ste_verbs(path="ste_dictionary.csv") -> list[str]:
    try:
        from stevox.ste import load_ste_dictionary
        return load_ste_dictionary(path).verbs
    except Exception:
        return []


_IDENT = re.compile(r"`([^`]{2,40})`")


class Prompter:
    """Builds the same system prompt the app would, with some variety (vocab list, STE verb list on/off)."""

    def __init__(self, verbs: list[str]):
        self.verbs = verbs

    def system_for(self, row: Row, rng: random.Random) -> tuple[str, str]:
        if row.task == "transcript":
            return RAW_SYSTEM, RAW_INSTRUCTION
        vocab = list(DEFAULT_VOCAB)
        if rng.random() < 0.5:  # like a user's vocab.txt: sometimes holds the names in this request
            vocab += [m for m in _IDENT.findall(row.target) if rng.random() < 0.7]
        if rng.random() < 0.3:
            vocab += rng.sample(["useAuth", "parseConfig", "UsersController", "Supabase", "Turborepo", "Prisma",
                                 "tRPC", "Celery", "Zod", "vite.config.ts"], 3)
        verbs = self.verbs if (self.verbs and rng.random() < 0.6) else None
        return build_system_prompt(vocab, verbs), INSTRUCTION


def load_audio16(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return x if x.ndim == 1 else x.mean(1)


def encode(processor, row: Row, audio: np.ndarray, system: str, instruction: str, with_answer: bool):
    msgs = build_messages(audio, system, instruction, row.context)
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt")
    if not with_answer:
        return {k: v[0] for k, v in prompt.items()}
    full = processor.apply_chat_template(msgs + [{"role": "assistant", "content": [{"type": "text", "text": row.target}]}],
                                         add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt")
    n = prompt["input_ids"].shape[1]
    ids = full["input_ids"][0]
    assert torch.equal(ids[:n], prompt["input_ids"][0]), "chat template changed the prompt when the answer was added"
    labels = ids.clone()
    labels[:n] = -100
    out = {k: v[0] for k, v in full.items()}
    out["labels"] = labels
    return out


class TrainSet(torch.utils.data.Dataset):
    """Each time a clip is used it gets a new random condition (quiet, whisper, noisy...)."""

    def __init__(self, rows: list[Row], processor, prompter: Prompter, seed=0, context_prob=0.1):
        self.rows, self.proc, self.prompter = rows, processor, prompter
        self.seed, self.epoch, self.context_prob = seed, 0, context_prob
        self.instructions = [r.target for r in rows if r.task == "instruction"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, self.epoch, i)))
        nrng = np.random.default_rng(rng.getrandbits(32))
        row = self.rows[i]
        if row.task == "instruction" and self.instructions and rng.random() < self.context_prob:
            # the app sends earlier chunks' output as context; the model must not repeat it
            row = Row(row.audio, row.task, row.target, row.group, context=rng.choice(self.instructions))
        cond = pick_condition(nrng)
        audio = app_input(load_audio16(row.audio), cond, nrng)
        system, instruction = self.prompter.system_for(row, rng)
        return encode(self.proc, row, audio, system, instruction, with_answer=True)


def collate(batch: list[dict], pad_id: int, left=False) -> dict:
    """Pad a list of single examples into one batch. Text: right-padded for training, left for generation."""
    L = max(b["input_ids"].shape[0] for b in batch)
    T = max(b["input_features"].shape[0] for b in batch)
    out = {k: [] for k in batch[0]}
    for b in batch:
        n = L - b["input_ids"].shape[0]
        for k in ("input_ids", "attention_mask", "mm_token_type_ids", "labels"):
            if k not in b:
                continue
            fill = {"input_ids": pad_id, "labels": -100}.get(k, 0)
            pad = torch.full((n,), fill, dtype=b[k].dtype)
            out[k].append(torch.cat([pad, b[k]]) if left else torch.cat([b[k], pad]))
        m = T - b["input_features"].shape[0]
        out["input_features"].append(torch.cat([b["input_features"], b["input_features"].new_zeros(m, b["input_features"].shape[1])]))
        out["input_features_mask"].append(torch.cat([b["input_features_mask"], b["input_features_mask"].new_zeros(m)]))
    return {k: torch.stack(v) for k, v in out.items() if v}
