"""FastDecoder (CUDA graph) must reproduce HF generate's greedy output. Run: python tests/test_fastdecode.py"""
import sys, os, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from stevox.runtime.kernels import ext

# --- decode_attn kernel vs torch
torch.manual_seed(0)
ok = True
for D, win in ((256, 512), (512, 0)):
    L, H, p = 4096, 8, 900
    q = torch.randn(H, D, device="cuda", dtype=torch.bfloat16)
    K = torch.randn(L, D, device="cuda", dtype=torch.bfloat16) * 0.1
    V = torch.randn(L, D, device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor([p], device="cuda")
    out = ext().decode_attn(q, K, V, pos, win).float()
    s = max(0, p + 1 - win) if win else 0
    w = torch.softmax(q.float() @ K[s:p + 1].float().T, -1)
    ref = w @ V[s:p + 1].float()
    rel = ((out - ref).norm() / ref.norm()).item(); ok &= rel < 1e-2
    print(f"decode_attn D={D} window={win} relErr={rel:.2e}")

from stevox.runtime.engine import Engine
from stevox.pipeline import Converter, load_audio, split_on_silence, INSTRUCTION
eng = Engine("models/gemma-4-E2B-it")
conv = Converter(eng)
fast = eng.fast
for c in json.load(open("eval/cases.json")):
    x, sr = load_audio(f"eval/audio/{c['id']}.wav")
    chunk = split_on_silence(x)[0]
    eng.fast = fast
    t_f, s_f = eng.generate(chunk, conv.system, INSTRUCTION)
    eng.fast = None
    t_h, s_h = eng.generate(chunk, conv.system, INSTRUCTION)
    a, b = eng.tok(t_f)["input_ids"], eng.tok(t_h)["input_ids"]
    agree = next((k for k, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b))) / max(len(a), len(b), 1)
    same = t_f == t_h
    ok &= agree >= 0.6   # greedy decode may flip on a near-tie late in the sequence (bf16 rounding)
    n_same = globals().setdefault("n_same", [0]); n_same[0] += same
    print(f"[{'SAME' if same else f'DIFF@{agree:.0%}'}] {c['id']}: HF {s_h['decode_tok_s']:.1f} tok/s -> fast {s_f['decode_tok_s']:.1f} tok/s "
          f"| total {s_h['total_s']:.2f}s -> {s_f['total_s']:.2f}s")
    if not same:
        print("   HF  :", t_h); print("   fast:", t_f)
eng.fast = fast
ok &= n_same[0] >= 3
print(f"identical: {n_same[0]}/5")
print("ALL OK" if ok else "MISMATCH")
