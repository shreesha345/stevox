"""Long (multi-chunk) dictation, quiet/noisy mic levels, and calling from a worker thread like the app does."""
import sys, os, threading, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from stevox.runtime.engine import Engine
from stevox.pipeline import Converter, load_audio, split_on_silence, SR

cases = {c["id"]: c for c in json.load(open("eval/cases.json"))}
eng = Engine("models/gemma-4-E2B-it", verbose=False)
conv = Converter(eng)
ok = True

# 1) ~45 s dictation: three requests separated by short pauses
ids = ["auth_refactor", "steps", "error_500"]
gap = np.zeros(int(0.6 * SR), np.float32)
parts = [load_audio(f"eval/audio/{i}.wav")[0] for i in ids]
long = np.concatenate(sum(([p, gap] for p in parts), [])[:-1])
chunks = split_on_silence(long)
print(f"long: {len(long)/SR:.1f}s -> chunks {[round(len(c)/SR,1) for c in chunks]}")
ok &= all(len(c) / SR <= 30 for c in chunks)
r = conv(long)
print("output:\n" + r.text)
low = r.text.lower()
for i in ids:
    hit = all(m.lower() in low for m in cases[i]["must"]); print(f"  {i}: {'kept' if hit else 'MISSING'}")
lines = [l.strip().lower() for l in r.text.splitlines() if l.strip()]
dups = len(lines) - len(set(lines)); print(f"  duplicate lines: {dups}")
ok &= dups == 0 and all(m.lower() in low for m in cases["auth_refactor"]["must"] + cases["steps"]["must"])

# 2) quiet + noisy microphone
x, sr = load_audio("eval/audio/flag_bug.wav")
rng = np.random.default_rng(0)
for gain, noise in ((0.03, 0.0005), (0.01, 0.0003), (0.3, 0.01)):
    y = (x * gain + rng.normal(0, noise, x.shape)).astype(np.float32)
    out = conv(y, sr).text
    good = "quiet" in out.lower() and ("config" in out.lower() or "pars" in out.lower())
    ok &= good
    print(f"gain {gain} noise {noise}: {'OK  ' if good else 'FAIL'} {out!r}")

# 3) worker thread (the app runs conv() off the main thread; CUDA graph captured on main)
res = {}
t = threading.Thread(target=lambda: res.setdefault("r", conv(x, sr)))
t.start(); t.join()
good = "quiet" in res["r"].text.lower(); ok &= good
print(f"thread: {'OK' if good else 'FAIL'} {res['r'].text!r}")
print(f"peak VRAM reserved during requests: {torch.cuda.max_memory_reserved()/2**30:.2f} GB")
print("ALL OK" if ok else "FAILURES")
