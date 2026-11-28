"""Correctness + speed of stevox CUDA kernels vs torch references. Run: python tests/test_kernels.py"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from stevox.runtime.kernels import ext
from stevox.runtime.quant import quantize_w4, W4Linear, GROUP

torch.manual_seed(0)
dev = "cuda"
E = ext()


def ref_dequant(q, sz, N, K):
    shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)
    nib = ((q.unsqueeze(-1) >> shifts) & 0xF).view(N, K // GROUP, GROUP).float()
    return (nib * sz[..., 0:1].float() + sz[..., 1:2].float()).view(N, K)


def bench(fn, iters=200):
    for _ in range(10): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / iters * 1e6


ok = True
# Gemma 4 E2B shapes: q/o, MLP up (x1, x2 wide), MLP down, lm_head
for N, K in [(2048, 1536), (1536, 2048), (6144, 1536), (12288, 1536), (1536, 12288), (262144, 1536)]:
    w = torch.randn(N, K, device=dev) * 0.02
    q, sz = quantize_w4(w)
    wd = ref_dequant(q, sz, N, K)
    qerr = (wd - w).abs().max().item()
    # dequant kernel
    buf = torch.empty(N * K, dtype=torch.bfloat16, device=dev)
    d = E.dequant_w4(q, sz, buf)
    e_dq = (d.float() - wd).abs().max().item()
    for M in (1, 4):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        y = E.gemv_w4(x, q, sz).float()
        yr = x.float() @ wd.T
        rel = ((y - yr).norm() / yr.norm()).item()
        ok &= rel < 1e-2 and e_dq < 1e-2
        print(f"N={N:6d} K={K:5d} M={M} quantErr={qerr:.4f} dequantErr={e_dq:.2e} gemvRelErr={rel:.2e}")
    x = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
    wb = w.to(torch.bfloat16)
    t_ref = bench(lambda: F.linear(x, wb))
    t_w4 = bench(lambda: E.gemv_w4(x, q, sz))
    gbs = (q.numel() * 4 + sz.numel() * 2) / (t_w4 * 1e-6) / 1e9
    print(f"   decode: bf16 cuBLAS {t_ref:7.1f}us | int4 stevox {t_w4:7.1f}us  ({t_ref/t_w4:.2f}x, {gbs:.0f} GB/s)")
    del wb, w, buf

# fused GeGLU
N, K = 6144, 1536
wg, wu = torch.randn(N, K, device=dev) * .02, torch.randn(N, K, device=dev) * .02
qg, szg = quantize_w4(wg); qu, szu = quantize_w4(wu)
x = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
y = E.gemv_w4_geglu(x, qg, szg, qu, szu).float()
xg = x.float() @ ref_dequant(qg, szg, N, K).T; xu = x.float() @ ref_dequant(qu, szu, N, K).T
yr = F.gelu(xg, approximate="tanh") * xu
rel = ((y - yr).norm() / yr.norm()).item(); ok &= rel < 1e-2
t_sep = bench(lambda: F.gelu(E.gemv_w4(x, qg, szg), approximate="tanh") * E.gemv_w4(x, qu, szu))
t_fus = bench(lambda: E.gemv_w4_geglu(x, qg, szg, qu, szu))
print(f"geglu relErr={rel:.2e}  separate {t_sep:.1f}us -> fused {t_fus:.1f}us")

# rmsnorm
for H in (1536, 256):
    xx = torch.randn(7, H, device=dev, dtype=torch.bfloat16) * 3
    ww = torch.randn(H, device=dev, dtype=torch.bfloat16)
    rr = torch.randn(7, H, device=dev, dtype=torch.bfloat16)
    xf = xx.float(); ref = (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5) * ww.float()).to(torch.bfloat16)
    out = E.rmsnorm(xx, ww, None, 1e-6); e1 = (out.float() - ref.float()).abs().max().item()
    out2 = E.rmsnorm(xx, ww, rr, 1e-6); e2 = (out2.float() - (rr + ref).float()).abs().max().item()
    ok &= e1 < 0.05 and e2 < 0.1
    print(f"rmsnorm H={H} err={e1:.3e} +res err={e2:.3e}")

# W4Linear prefill path
lin = torch.nn.Linear(1536, 6144, bias=False, device=dev)
wl = W4Linear.from_linear(lin)
xp = torch.randn(1, 300, 1536, device=dev, dtype=torch.bfloat16)
yp = wl(xp).float(); yr = xp.float() @ ref_dequant(wl.qweight, wl.sz, 6144, 1536).T
rel = ((yp - yr).norm() / yr.norm()).item(); ok &= rel < 1e-2
print(f"W4Linear prefill M=300 relErr={rel:.2e}")
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
