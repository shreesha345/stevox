"""Hourly progress email: what stage the run is at, data sizes, training loss, accuracy checks, evals, time left.
Also copies all logs to a private Hugging Face repo (Shreesha/stevox-training-logs) so nothing is lost.

    python3 training/cloud/report.py            # one report now
    python3 training/cloud/report.py --every 60 # one report every 60 minutes (runs until killed)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import notify  # noqa: E402

RUN = Path("runs/stevox")
T0 = time.time()


def lines(p):
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def count(p):
    return len(lines(p))


def events(p):
    out = []
    for l in lines(p):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def wer_line(q):
    parts = []
    for c, name in (("clean", "normal"), ("very_quiet", "very quiet"), ("whisper", "whisper")):
        s, d, i = q.get(f"{c}_speech_wer"), q.get(f"{c}_dictation_wer"), q.get(f"{c}_instr_chrf")
        parts.append(f"{name}: speech WER {s}%, dictation WER {d}%, instruction chrF {i}")
    return "\n    ".join(parts)


def build():
    cap = int(os.environ.get("CAP_END", "0"))
    left = f"{(cap - time.time()) / 3600:.1f} h" if cap else "?"
    r = [f"Time until the server deletes itself: {left}", ""]
    r.append("DATA")
    r.append(f"  coding requests written by Gemma 31B: {count('data/dictation/pairs.jsonl')}")
    spoken = sum(count(p) for p in Path("data/dictation").glob("train*.jsonl"))
    r.append(f"  coding requests spoken (train clips): {spoken}")
    sp = lines(RUN / "speech.log")
    r.append(f"  real speech download: {sp[-1].strip() if sp else 'not started'}")
    r.append("")
    ev = events(RUN / "train_log.jsonl")
    steps = [e for e in ev if e.get("event") == "step"]
    vals = [e for e in ev if e.get("event") in ("val", "val_final")]
    quick = [e for e in ev if e.get("event") == "quick_eval"]
    sched = [e for e in ev if e.get("event") == "schedule"]
    r.append("TRAINING")
    if steps:
        s = steps[-1]
        total = sched[-1]["steps"] if sched else "?"
        r.append(f"  step {s['step']} of {total} | loss {s['loss']} | {s['sec_per_step']} s/step | "
                 f"{s['tok_per_s']} tokens/s | GPU memory {s['mem_gb']} GB")
        hist = steps[::max(1, len(steps) // 8)][-8:]
        r.append("  loss trend: " + " -> ".join(f"{h['loss']}" for h in hist))
    else:
        r.append("  not started yet")
    if vals:
        r.append("  validation loss (lower is better): " + ", ".join(f"step {v['step']}: {v['val_loss']}" for v in vals[-6:]))
    if quick:
        r.append("")
        r.append("ACCURACY CHECKS (held-out clips; WER lower is better, chrF higher is better)")
        r.append(f"  before training:\n    {wer_line(quick[0])}")
        if len(quick) > 1:
            r.append(f"  now (step {quick[-1]['step']}):\n    {wer_line(quick[-1])}")
    for name in ("eval_base", "eval_tuned"):
        p = RUN / f"{name}.json"
        if p.exists():
            a = json.loads(p.read_text(encoding="utf-8"))
            r.append("")
            r.append(f"FULL EVAL: {'original model' if name == 'eval_base' else 'fine-tuned model'}")
            for c, v in a["conditions"].items():
                r.append(f"  {c}: " + ", ".join(f"{k} {x}" for k, x in v.items()))
    r.append("")
    r.append("LAST PIPELINE LINES")
    r += ["  " + l for l in lines(RUN / "pipeline.log")[-8:]]
    return "\n".join(r)


def upload_logs():
    tok = notify.secret("HF_TOKEN")
    if not tok or not RUN.exists():
        return
    try:
        from huggingface_hub import HfApi
        a = HfApi(token=tok)
        repo = "Shreesha/stevox-training-logs"
        a.create_repo(repo, private=True, exist_ok=True)
        a.upload_folder(folder_path=str(RUN), repo_id=repo, path_in_repo=f"run-{time.strftime('%m%d', time.gmtime(T0))}",
                        allow_patterns=["*.log", "*.jsonl", "*.json", "*.md", "*.png"])
    except Exception as e:
        print("log upload failed:", e, flush=True)


def once(n):
    body = build()
    print(notify.email(f"hourly report #{n}", body), flush=True)
    upload_logs()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=0, help="minutes between reports (0 = once)")
    a = ap.parse_args()
    n = 1
    once(n)
    while a.every:
        time.sleep(a.every * 60)
        n += 1
        once(n)
