"""Write coding-dictation examples: what a developer SAYS, and the clean instruction the agent SHOULD get.

There is no public dataset of "messy spoken request -> clean instruction" for coding agents, so a large
open model (Gemma 4 31B) writes them. Each example mixes a tech stack, a task and a speaking style, so the
set covers many situations. The instruction follows the same ASD-STE100 rules the app uses.

    python -m training.make_dictation --out data/dictation --minutes 70
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from stevox.ste import CLEAR_RULES, STE_RULES, STEDictionary, simplify

STACKS = ["Python", "FastAPI", "Django", "Flask", "pandas and numpy", "PyTorch", "React", "Next.js", "TypeScript",
          "Node.js and Express", "Vue", "Svelte", "Go", "Rust", "Java Spring", "Kotlin Android", "Swift iOS", "C++",
          "C# .NET", "Ruby on Rails", "PHP Laravel", "SQL and Postgres", "Redis", "Docker", "Kubernetes",
          "GitHub Actions CI", "Terraform", "AWS Lambda", "Bash scripts", "CUDA kernels", "Unity C#", "Electron",
          "React Native", "GraphQL", "MongoDB", "Tailwind CSS", "pytest", "Jest", "git", "Linux server config"]
TASKS = ["fix a bug", "add a feature", "refactor code", "rename things", "write tests", "speed up slow code",
         "add error handling", "change an API endpoint", "update a config or env variable", "add logging",
         "change the UI layout or styling", "write a database migration", "fix a failing CI build",
         "remove dead code", "add input validation", "explain then change some code", "upgrade a dependency",
         "add a command line flag", "change a data model", "handle an edge case", "add caching",
         "fix a security problem", "add a multi-step plan of 2 to 4 steps", "review and clean up a file",
         "set up a new small module", "change how errors are shown to users", "make code async",
         "add pagination", "add authentication checks", "write or fix documentation"]
STYLES = ["very rambling with lots of filler words", "changes their mind halfway (no wait, actually...)",
          "uses buzzwords and corporate speak", "short and a bit vague", "gives exact numbers, file names and status codes",
          "lists several steps out of order", "repeats the same request twice in different words",
          "hesitant and polite, lots of hedging", "fast and casual", "explains the background first, then the request"]

PROMPT = """You write training data for a voice-dictation tool that programmers use to talk to an AI coding agent.

Write {n} different examples. Topic: {stack}. Task type: {task}. Speaking style: {style}.

For each example:
SPOKEN: exactly what the developer says out loud. Natural, messy speech: filler words (um, uh, like, so, basically,
you know, kind of, I mean), repetition, hedging, buzzwords, self-corrections ("no wait, I mean ..."), vague words.
Say code names the way people say them out loud: "the get user function", "user underscore id", "the dot env file",
"index dot ts", "five hundred error". Between 15 and 110 words. Plain text only, no markdown, no quotes.
WRITTEN: the instruction the coding agent should receive.
{clear}
Also follow these rules:
{rules}
- Apply self-corrections: keep only the final version of what the speaker wanted.
- Keep every number, status code, name and constraint. Write numbers as digits.
- Put code identifiers and file names in backticks, with the most likely spelling (getUser, user_id, .env, index.ts).
- Do not add anything the speaker did not ask for.

Use exactly this format, and separate examples with a line containing only ===
SPOKEN: ...
WRITTEN: ...
==="""

PAIR = re.compile(r"SPOKEN:\s*(.+?)\s*WRITTEN:\s*(.+?)\s*(?:===|$)", re.S)
_CLEAN = STEDictionary()


def parse(text: str) -> list[dict]:
    out = []
    for spoken, written in PAIR.findall(text):
        spoken = " ".join(spoken.split()).strip(' "')
        lines = [simplify(l.strip(), _CLEAN).text for l in written.strip().splitlines() if l.strip()]
        written = "\n".join(l for l in lines if l)
        ns, nw = len(spoken.split()), len(written.split())
        if 12 <= ns <= 130 and 8 <= nw <= max(40, int(ns * 1.2)) and "SPOKEN" not in written:
            out.append({"spoken": spoken, "written": written})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gemma-4-31B-it")
    ap.add_argument("--out", type=Path, default=Path("data/dictation"))
    ap.add_argument("--minutes", type=float, default=70)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--per-prompt", type=int, default=6)
    ap.add_argument("--max-pairs", type=int, default=20000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    rng = random.Random(0)
    seen, n_pairs, t_end = set(), 0, time.time() + a.minutes * 60
    raw = open(a.out / "pairs.jsonl", "a", encoding="utf-8")
    while time.time() < t_end and n_pairs < a.max_pairs:
        prompts, meta = [], []
        for _ in range(a.batch):
            m = dict(stack=rng.choice(STACKS), task=rng.choice(TASKS), style=rng.choice(STYLES))
            msg = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(n=a.per_prompt, clear=CLEAR_RULES, rules=STE_RULES, **m)}]}]
            prompts.append(proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False))
            meta.append(m)
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=1600, do_sample=True, temperature=1.0, top_p=0.95)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for m, t in zip(meta, texts):
            for p in parse(t):
                key = hashlib.sha1(p["spoken"].lower().encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                p.update(m, split="test" if int(key, 16) % 25 == 0 else "train")
                raw.write(json.dumps(p, ensure_ascii=False) + "\n")
                n_pairs += 1
        raw.flush()
        print(f"pairs: {n_pairs}  ({(t_end - time.time()) / 60:.0f} min left)", flush=True)
    print(f"done: {n_pairs} pairs", flush=True)
    if n_pairs < 500:
        raise SystemExit("too few dictation pairs")


if __name__ == "__main__":
    main()
