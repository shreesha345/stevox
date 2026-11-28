"""Fine-tune Gemma 4 E2B with LoRA: small add-on weights, the original model stays frozen.

LoRA (rank 16) is added to the text layers (attention + MLP) and, smaller (rank 8), to the audio encoder,
so the model can adapt both to hard audio (whisper, noise) and to the instruction style.
Training stops at --deadline (wall clock), saving a checkpoint every 30 minutes, so the cloud budget is never
exceeded.

    python -m training.train --model models/gemma-4-E2B-it --out runs/stevox --deadline 2026-11-29T18:00:00+00:00
    python -m training.train ... --smoke      # 20 steps: checks memory and speed only
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

from .dataset import Prompter, TrainSet, collate, load_rows, ste_verbs

TEXT_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
AUDIO_TARGETS = r".*audio_tower\.layers\.\d+\..*\.linear$"


def load_model(path, device="cuda"):
    model = Gemma4ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.audio_config._attn_implementation = "eager"  # the audio tower has no SDPA path
    return model.to(device)


def add_lora(model, audio=True):
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=f"({TEXT_TARGETS})|({AUDIO_TARGETS})" if audio else TEXT_TARGETS,
                     rank_pattern={AUDIO_TARGETS: 8}, alpha_pattern={AUDIO_TARGETS: 16})
    return get_peft_model(model, cfg)


def log(path, **kw):
    kw["time"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    print(json.dumps(kw), flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(kw) + "\n")


@torch.no_grad()
def val_loss(model, loader, max_batches=25):
    model.eval()
    tot = n = 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.cuda() for k, v in b.items()}
        b["input_features"] = b["input_features"].to(torch.bfloat16)
        tot += model(**b).loss.item()
        n += 1
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gemma-4-E2B-it")
    ap.add_argument("--speech", default="data/speech")
    ap.add_argument("--dictation", default="data/dictation")
    ap.add_argument("--out", type=Path, default=Path("runs/stevox"))
    ap.add_argument("--deadline", default="", help="ISO time; training stops and saves before it")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-audio-lora", action="store_true")
    ap.add_argument("--save-every-min", type=float, default=30)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logf = a.out / "train_log.jsonl"
    torch.manual_seed(0)
    random.seed(0)

    proc = AutoProcessor.from_pretrained(a.model)
    pad = proc.tokenizer.pad_token_id
    prompter = Prompter(ste_verbs())
    train_rows = load_rows(a.speech, a.dictation, "train")
    val_rows = random.Random(1).sample(load_rows(a.speech, a.dictation, "test"), k=min(200, len(load_rows(a.speech, a.dictation, "test"))))
    tasks = {t: sum(r.task == t for r in train_rows) for t in ("transcript", "instruction")}
    log(logf, event="data", train=len(train_rows), val=len(val_rows), **tasks, ste_verbs=len(prompter.verbs))

    ds = TrainSet(train_rows, proc, prompter)
    vs = TrainSet(val_rows, proc, prompter, seed=123)
    mk = lambda d, shuf: torch.utils.data.DataLoader(d, batch_size=a.micro, shuffle=shuf, num_workers=a.workers,
                                                     collate_fn=lambda b: collate(b, pad), persistent_workers=False,  # new workers each epoch -> new augmentations
                                                     prefetch_factor=4 if a.workers else None, drop_last=shuf)
    loader, vloader = mk(ds, True), mk(vs, False)

    model = add_lora(load_model(a.model), audio=not a.no_audio_lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(logf, event="model", trainable_params=trainable, gpu=torch.cuda.get_device_name(0))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))

    deadline = dt.datetime.fromisoformat(a.deadline).timestamp() if a.deadline else float("inf")
    planned = int(len(loader) * a.epochs / a.accum)
    if a.smoke:
        planned = 20
    sched = {"total": planned, "warm": min(100, max(5, planned // 20))}

    def lr_at(step):
        if step < sched["warm"]:
            return a.lr * (step + 1) / sched["warm"]
        p = min(1.0, (step - sched["warm"]) / max(1, sched["total"] - sched["warm"]))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def save(tag):
        d = a.out / tag
        model.save_pretrained(d)
        log(logf, event="saved", path=str(d), step=step)

    model.train()
    step, micro_i, t0, t_save, tok_count, best = 0, 0, time.time(), time.time(), 0, float("inf")
    epoch, done = 0, False
    while not done:
        ds.epoch = epoch
        for b in loader:
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            b["input_features"] = b["input_features"].to(torch.bfloat16)
            loss = model(**b).loss / a.accum
            loss.backward()
            tok_count += int(b["attention_mask"].sum())
            micro_i += 1
            if micro_i % a.accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            el = time.time() - t0
            if step == 30 and not a.smoke:  # measured speed: shrink the schedule to fit the deadline
                sec = el / step
                fit = int((deadline - time.time() - 15 * 60) / sec) + step if deadline < float("inf") else planned
                sched["total"] = max(step + 10, min(planned, fit))
                log(logf, event="schedule", sec_per_step=round(sec, 2), planned_steps=planned, steps=sched["total"])
            if step % 10 == 0 or a.smoke:
                log(logf, event="step", step=step, loss=round(loss.item() * a.accum, 4), lr=lr_at(step),
                    tok_per_s=int(tok_count / el), sec_per_step=round(el / step, 2),
                    mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            if step % 250 == 0:
                v = val_loss(model, vloader)
                log(logf, event="val", step=step, val_loss=round(v, 4))
                if v < best:
                    best = v
                    save("best")
            if time.time() - t_save > a.save_every_min * 60:
                save("last")
                t_save = time.time()
            if step >= sched["total"] or time.time() > deadline - 10 * 60:
                done = True
                break
        epoch += 1
    v = val_loss(model, vloader)
    log(logf, event="val_final", step=step, val_loss=round(v, 4), epochs=round(step * a.accum * a.micro / len(ds), 2))
    save("final")
    if v < best:
        best = v
        save("best")


if __name__ == "__main__":
    main()
