"""Asymmetric int4 (group 64) weight quantization + nn.Linear replacement using custom CUDA kernels."""
import torch
from torch import nn

from .kernels import ext

GROUP = 64
# Above this many tokens, dequantize to bf16 and use cuBLAS tensor cores (prefill).
GEMV_MAX_M = 8


@torch.no_grad()
def quantize_w4(w: torch.Tensor):
    """w: [N, K] float -> (qweight int32 [N, K/8], sz fp16 [N, K/64, 2])."""
    N, K = w.shape
    assert K % GROUP == 0, (N, K)
    g = w.float().view(N, K // GROUP, GROUP)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15.0).clamp_min(1e-8)
    q = torch.round((g - lo) / scale).clamp_(0, 15).to(torch.int32).view(N, K // 8, 8)
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int64)
    packed = (q.to(torch.int64) << shifts).sum(-1)  # in [0, 2^32)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    sz = torch.cat([scale, lo], -1).to(torch.float16).contiguous()
    return packed.contiguous(), sz


class W4Linear(nn.Module):
    """Drop-in for bias-free nn.Linear with int4 weights. bf16 activations in/out."""

    _scratch: dict = {}  # shared dequant buffer per device (prefill path)

    def __init__(self, qweight, sz, in_features, out_features):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qweight", qweight, persistent=True)
        self.register_buffer("sz", sz, persistent=True)

    @classmethod
    def from_linear(cls, lin: nn.Linear, device="cuda"):
        assert lin.bias is None
        q, sz = quantize_w4(lin.weight.data.to(device))
        return cls(q, sz, lin.in_features, lin.out_features)

    def dequant(self):
        n = self.out_features * self.in_features
        buf = W4Linear._scratch.get(self.qweight.device)
        if buf is None or buf.numel() < n:
            buf = torch.empty(n, dtype=torch.bfloat16, device=self.qweight.device)
            W4Linear._scratch[self.qweight.device] = buf
        return ext().dequant_w4(self.qweight, self.sz, buf[:n])

    def forward(self, x):
        x = x.to(torch.bfloat16).contiguous()
        m = x.numel() // self.in_features
        if m <= GEMV_MAX_M:
            return ext().gemv_w4(x, self.qweight, self.sz)
        return torch.nn.functional.linear(x, self.dequant())

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, int4-g{GROUP}"
