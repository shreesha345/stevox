// stevox CUDA kernels — tuned for Ada (sm_89, RTX 4060 Laptop, 8 GB, ~256 GB/s).
//
// Weight format ("W4G64", asymmetric int4, group size 64 along K):
//   qweight : int32 [N, K/8]  — 8 nibbles per word, nibble j of word w = W[n, 8*w + j]
//   sz      : half2 [N, K/64] — (scale, zero) per group;  w = q * scale + zero
//
// Batch-1 decode is memory-bound: a 4-bit weight stream is ~3.6x less traffic than bf16,
// so GEMV speed ~= bytes moved. Each warp owns ROWS_PER_WARP output rows; each lane reads
// 16 B of weights (32 nibbles) per step with a single 128-bit load and keeps x in L1.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define GROUP 64
#define WARP 32

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}

// Dot product of 32 int4 weights (one uint4) with 32 bf16 activations (four uint4), one scale/zero.
// Uses: sum((q*s+z) * x) = s*sum(q*x) + z*sum(x)
__device__ __forceinline__ void dot32(const uint4 w, const uint4* __restrict__ xv, float& acc_q, float& acc_x) {
    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 xx = __ldg(xv + i);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xx);
        uint32_t q = ws[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            acc_q += (float)(q & 0xF) * xf.x + (float)((q >> 4) & 0xF) * xf.y;
            acc_x += xf.x + xf.y;
            q >>= 8;
        }
    }
}

// One step = 32 weights = half a group. Lane-level loop over K in units of 32.
template <int ROWS>
__global__ void __launch_bounds__(256) gemv_w4_kernel(
    const __nv_bfloat16* __restrict__ x,   // [M, K]
    const uint32_t* __restrict__ qw,       // [N, K/8]
    const half2* __restrict__ sz,          // [N, K/64]
    __nv_bfloat16* __restrict__ y,         // [M, N]
    int N, int K) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    const int row0 = warp * ROWS;
    const int m = blockIdx.y;
    if (row0 >= N) return;
    const int steps = K / 32;  // 32-weight chunks per row
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * K);

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;

    for (int s = lane; s < steps; s += WARP) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int n = row0 + r;
            if (n < N) {
                const uint4 w = __ldg(reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8)) + s);
                const float2 g = __half22float2(sz[(size_t)n * (K / GROUP) + (s >> 1)]);
                float aq = 0.f, ax = 0.f;
                dot32(w, xv + s * 4, aq, ax);
                acc[r] += g.x * aq + g.y * ax;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < N) y[(size_t)m * N + row0 + r] = __float2bfloat16(v);
    }
}

// Fused MLP front half: y = gelu_tanh(Wg x) * (Wu x). Saves one launch and one round trip.
template <int ROWS>
__global__ void __launch_bounds__(256) gemv_w4_geglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ qg, const half2* __restrict__ szg,
    const uint32_t* __restrict__ qu, const half2* __restrict__ szu,
    __nv_bfloat16* __restrict__ y, int N, int K) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    const int row0 = warp * ROWS;
    const int m = blockIdx.y;
    if (row0 >= N) return;
    const int steps = K / 32;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    float ag[ROWS], au[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { ag[r] = 0.f; au[r] = 0.f; }

    for (int s = lane; s < steps; s += WARP) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int n = row0 + r;
            if (n < N) {
                const size_t wo = (size_t)n * (K / 8);
                const size_t so = (size_t)n * (K / GROUP) + (s >> 1);
                const uint4 wg = __ldg(reinterpret_cast<const uint4*>(qg + wo) + s);
                const uint4 wu = __ldg(reinterpret_cast<const uint4*>(qu + wo) + s);
                const float2 gg = __half22float2(szg[so]);
                const float2 gu = __half22float2(szu[so]);
                float q1 = 0.f, x1 = 0.f, q2 = 0.f, x2 = 0.f;
                dot32(wg, xv + s * 4, q1, x1);
                dot32(wu, xv + s * 4, q2, x2);
                ag[r] += gg.x * q1 + gg.y * x1;
                au[r] += gu.x * q2 + gu.y * x2;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float g = warp_sum(ag[r]);
        float u = warp_sum(au[r]);
        if (lane == 0 && row0 + r < N) y[(size_t)m * N + row0 + r] = __float2bfloat16(gelu_tanh(g) * u);
    }
}

// Dequantize to bf16 [N, K] — used for prefill (M large), followed by a cuBLAS tensor-core GEMM.
__global__ void dequant_w4_kernel(const uint32_t* __restrict__ qw, const half2* __restrict__ sz,
                                  __nv_bfloat16* __restrict__ out, int N, int K) {
    const size_t words = (size_t)N * (K / 8);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) {
        const size_t n = i / (K / 8);
        const size_t k = (i % (K / 8)) * 8;
        const float2 g = __half22float2(sz[n * (K / GROUP) + k / GROUP]);
        uint32_t q = qw[i];
        __align__(16) __nv_bfloat162 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = __floats2bfloat162_rn((float)(q & 0xF) * g.x + g.y, (float)((q >> 4) & 0xF) * g.x + g.y);
            q >>= 8;
        }
        *reinterpret_cast<uint4*>(out + n * K + k) = *reinterpret_cast<uint4*>(o);
    }
}

// Fused RMSNorm (Gemma4: x * rsqrt(mean(x^2)+eps) * w, computed in fp32), optional residual add:
//   out = residual + norm(x) * w      (if residual given)
// One block per row; hidden <= 16384.
__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                               const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out,
                               int H, float eps) {
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * H;
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { float v = __bfloat162float(xr[i]); ss += v * v; }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = powf(red[0] / H + eps, -0.5f);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv;
        if (w) v *= __bfloat162float(w[i]);
        // match torch: normed computed in fp32, cast to bf16, then add residual in bf16
        __nv_bfloat16 nb = __float2bfloat16(v);
        if (residual) nb = __float2bfloat16(__bfloat162float(nb) + __bfloat162float(residual[(size_t)row * H + i]));
        out[(size_t)row * H + i] = nb;
    }
}

// Single-token decode attention (one KV head shared by all query heads, scaling = 1.0 as in Gemma 4).
// Position is read from device memory, so the kernel is CUDA-graph safe as the sequence grows.
// keys attended: [start, pos], start = pos+1-window for sliding layers (HF: kv_idx > q_idx - window).
template <int D>
__global__ void __launch_bounds__(256) decode_attn_kernel(
    const __nv_bfloat16* __restrict__ q,   // [H, D]
    const __nv_bfloat16* __restrict__ K,   // [L, D]
    const __nv_bfloat16* __restrict__ V,   // [L, D]
    __nv_bfloat16* __restrict__ out,       // [H, D]
    const int64_t* __restrict__ pos, int window) {
    extern __shared__ float scores[];
    __shared__ float qs[D];
    __shared__ float red[32];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int end = (int)pos[0] + 1;
    const int start = window > 0 ? max(0, end - window) : 0;
    const int n = end - start;
    for (int d = tid; d < D; d += blockDim.x) qs[d] = __bfloat162float(q[h * D + d]);
    __syncthreads();

    // scores: one warp per key, 8 bf16 per lane per step (128-bit loads)
    for (int j = warp; j < n; j += nw) {
        const uint4* kr = reinterpret_cast<const uint4*>(K + (size_t)(start + j) * D);
        float s = 0.f;
#pragma unroll
        for (int c = lane; c < D / 8; c += 32) {
            uint4 kv = __ldg(kr + c);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float2 kf = __bfloat1622float2(kb[e]);
                s += kf.x * qs[c * 8 + 2 * e] + kf.y * qs[c * 8 + 2 * e + 1];
            }
        }
        s = warp_sum(s);
        if (lane == 0) scores[j] = s;
    }
    __syncthreads();
    // softmax (fp32)
    float m = -INFINITY;
    for (int j = tid; j < n; j += blockDim.x) m = fmaxf(m, scores[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid < 32) {
        float v = tid < nw ? red[tid] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    m = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = tid; j < n; j += blockDim.x) { float e = __expf(scores[j] - m); scores[j] = e; sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = tid < nw ? red[tid] : 0.f;
        v = warp_sum(v);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = 1.f / red[0];
    // match torch: probabilities rounded to bf16 before P@V
    for (int j = tid; j < n; j += blockDim.x) scores[j] = __bfloat162float(__float2bfloat16(scores[j] * inv));
    __syncthreads();
    // output: two dims per thread-iteration, coalesced V rows
    for (int d = tid * 2; d < D; d += blockDim.x * 2) {
        float a0 = 0.f, a1 = 0.f;
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(V + (size_t)start * D + d);
        for (int j = 0; j < n; ++j) {
            float2 vf = __bfloat1622float2(vp[(size_t)j * (D / 2)]);
            a0 += scores[j] * vf.x; a1 += scores[j] * vf.y;
        }
        reinterpret_cast<__nv_bfloat162*>(out + h * D + d)[0] = __floats2bfloat162_rn(a0, a1);
    }
}

// ---- Flash-decoding (split-K) variant: grid = (SPLITS). Each block takes a chunk of keys and ALL
// query heads (GQA: 8 heads share one KV head, so each K/V row is read once), writes partial
// (max, sum, acc[H][D]) and a second kernel merges the splits.
template <int D, int H>
__global__ void __launch_bounds__(256) decode_attn_split_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    float* __restrict__ part_acc,  // [S, H, D]
    float* __restrict__ part_ml,   // [S, H, 2]
    const int64_t* __restrict__ pos, int window, int chunk) {
    __shared__ float qs[H * D];
    __shared__ float sc[H][64];      // scores for up to 64 keys per tile
    const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int end = (int)pos[0] + 1;
    const int start = window > 0 ? max(0, end - window) : 0;
    const int ch = (end - start + gridDim.x - 1) / gridDim.x;  // spread the live key range over all splits
    const int k0 = start + s * ch, k1 = min(end, k0 + ch);
    for (int i = tid; i < H * D; i += 256) qs[i] = __bfloat162float(q[i]);
    // per-thread output dims: thread handles dims d = tid*2 .. (+512 stride) for all heads
    constexpr int DP = (D + 511) / 512;    // dim-pairs per thread per head
    float acc[H][DP][2];
    float m[H], l[H];
#pragma unroll
    for (int h = 0; h < H; ++h) { m[h] = -INFINITY; l[h] = 0.f;
#pragma unroll
        for (int p = 0; p < DP; ++p) acc[h][p][0] = acc[h][p][1] = 0.f; }
    __syncthreads();
    for (int t0 = k0; t0 < k1; t0 += 64) {
        const int nt = min(64, k1 - t0);
        // scores: 8 warps x 8 keys each; lane covers D/32 dims
        for (int jj = warp; jj < nt; jj += 8) {
            const uint4* kr = reinterpret_cast<const uint4*>(K + (size_t)(t0 + jj) * D);
            float kf[D / 32];
#pragma unroll
            for (int c = 0; c < D / 256; ++c) {
                uint4 kv = __ldg(kr + lane + c * 32);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
                for (int e = 0; e < 4; ++e) { float2 f = __bfloat1622float2(kb[e]); kf[c * 8 + 2 * e] = f.x; kf[c * 8 + 2 * e + 1] = f.y; }
            }
#pragma unroll
            for (int h = 0; h < H; ++h) {
                float a = 0.f;
#pragma unroll
                for (int c = 0; c < D / 256; ++c)
#pragma unroll
                    for (int e = 0; e < 8; ++e) a += kf[c * 8 + e] * qs[h * D + (lane + c * 32) * 8 + e];
                a = warp_sum(a);
                if (lane == 0) sc[h][jj] = a;
            }
        }
        __syncthreads();
        // online softmax update per head (every thread keeps its own copy of m/l: same values)
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float tm = m[h];
            for (int j = 0; j < nt; ++j) tm = fmaxf(tm, sc[h][j]);
            const float corr = __expf(m[h] - tm);
            l[h] *= corr;
#pragma unroll
            for (int p = 0; p < DP; ++p) { acc[h][p][0] *= corr; acc[h][p][1] *= corr; }
            m[h] = tm;
        }
        for (int j = 0; j < nt; ++j) {
            const __nv_bfloat162* vr = reinterpret_cast<const __nv_bfloat162*>(V + (size_t)(t0 + j) * D);
            float2 vf[DP];
#pragma unroll
            for (int p = 0; p < DP; ++p) {
                const int d = tid * 2 + p * 512;
                vf[p] = d < D ? __bfloat1622float2(vr[d / 2]) : make_float2(0.f, 0.f);
            }
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const float pr = __expf(sc[h][j] - m[h]);
                l[h] += pr;
#pragma unroll
                for (int p = 0; p < DP; ++p) { acc[h][p][0] += pr * vf[p].x; acc[h][p][1] += pr * vf[p].y; }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int p = 0; p < DP; ++p) {
            const int d = tid * 2 + p * 512;
            if (d < D) {
                part_acc[((size_t)s * H + h) * D + d] = acc[h][p][0];
                part_acc[((size_t)s * H + h) * D + d + 1] = acc[h][p][1];
            }
        }
        if (tid == 0) { part_ml[(s * H + h) * 2] = m[h]; part_ml[(s * H + h) * 2 + 1] = l[h]; }
    }
}

template <int D, int H>
__global__ void decode_attn_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                         __nv_bfloat16* __restrict__ out, int S) {
    const int h = blockIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, part_ml[(s * H + h) * 2]);
    float L = 0.f;
    for (int s = 0; s < S; ++s) { float ms = part_ml[(s * H + h) * 2]; if (ms > -INFINITY) L += part_ml[(s * H + h) * 2 + 1] * __expf(ms - M); }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < S; ++s) { float ms = part_ml[(s * H + h) * 2]; if (ms > -INFINITY) a += part_acc[((size_t)s * H + h) * D + d] * __expf(ms - M); }
        out[h * D + d] = __float2bfloat16(a / L);
    }
}

// Fused per-layer attention prologue for one decode token:
//   q heads : RMSNorm(w_q) -> RoPE -> qout
//   k       : RMSNorm(w_k) -> RoPE -> Kbuf[pos]
//   v       : RMSNorm(no scale)    -> Vbuf[pos]
// RoPE (HF rotate_half convention): cos/sin(pos * inv_freq[d % (D/2)]), computed in-kernel from the
// device-side position, rounded to bf16 like HF. One block per head row (H + 2 blocks).
__global__ void qkv_post_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ wq,
                                const __nv_bfloat16* __restrict__ wk, const float* __restrict__ inv_freq,
                                const int64_t* __restrict__ pos, __nv_bfloat16* __restrict__ Kbuf,
                                __nv_bfloat16* __restrict__ Vbuf, __nv_bfloat16* __restrict__ qout,
                                int H, int D, int has_kv, float eps) {
    extern __shared__ float row[];
    __shared__ float red[32];
    const int b = blockIdx.x, tid = threadIdx.x;
    const bool is_q = b < H, is_k = b == H, is_v = b == H + 1;
    const __nv_bfloat16* src = qkv + (size_t)b * D;  // q heads, then k, then v
    const __nv_bfloat16* w = is_q ? wq : (is_k ? wk : nullptr);
    float ss = 0.f;
    for (int d = tid; d < D; d += blockDim.x) { float v = __bfloat162float(src[d]); row[d] = v; ss += v * v; }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) { float v = tid < (blockDim.x >> 5) ? red[tid] : 0.f; v = warp_sum(v); if (tid == 0) red[0] = v; }
    __syncthreads();
    const float inv = powf(red[0] / D + eps, -0.5f);
    for (int d = tid; d < D; d += blockDim.x) {
        float v = row[d] * inv;
        if (w) v *= __bfloat162float(w[d]);
        row[d] = __bfloat162float(__float2bfloat16(v));   // HF: norm output is bf16
    }
    __syncthreads();
    const int p = (int)pos[0];
    const int half = D / 2;
    for (int d = tid; d < D; d += blockDim.x) {
        float o;
        if (is_v) {
            o = row[d];
        } else {
            const float ang = (float)p * inv_freq[d % half];
            float sn, cs;
            sincosf(ang, &sn, &cs);
            cs = __bfloat162float(__float2bfloat16(cs));
            sn = __bfloat162float(__float2bfloat16(sn));
            const float rot = d < half ? -row[d + half] : row[d - half];
            o = row[d] * cs + rot * sn;
        }
        const __nv_bfloat16 ob = __float2bfloat16(o);
        if (is_q) qout[(size_t)b * D + d] = ob;
        else if (is_k) Kbuf[(size_t)p * D + d] = ob;
        else Vbuf[(size_t)p * D + d] = ob;
    }
}

torch::Tensor qkv_post(torch::Tensor qkv, torch::Tensor wq, c10::optional<torch::Tensor> wk, torch::Tensor inv_freq,
                       torch::Tensor pos, c10::optional<torch::Tensor> Kbuf, c10::optional<torch::Tensor> Vbuf,
                       int64_t H, int64_t D, double eps) {
    TORCH_CHECK(qkv.dtype() == torch::kBFloat16 && qkv.is_contiguous() && inv_freq.dtype() == torch::kFloat32);
    const bool has_kv = Kbuf.has_value();
    auto qout = torch::empty({H, D}, qkv.options());
    const int blocks = (int)H + (has_kv ? 2 : 0);
    qkv_post_kernel<<<blocks, 128, D * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), (const __nv_bfloat16*)wq.data_ptr(),
        has_kv ? (const __nv_bfloat16*)wk->data_ptr() : nullptr, inv_freq.data_ptr<float>(),
        (const int64_t*)pos.data_ptr(), has_kv ? (__nv_bfloat16*)Kbuf->data_ptr() : nullptr,
        has_kv ? (__nv_bfloat16*)Vbuf->data_ptr() : nullptr, (__nv_bfloat16*)qout.data_ptr(),
        (int)H, (int)D, has_kv, (float)eps);
    return qout;
}

// ---------------------------------------------------------------- host wrappers
static constexpr int ATTN_SPLITS = 32;

torch::Tensor decode_attn_split(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor pos, int64_t window,
                                torch::Tensor work) {
    // work: float32 buffer of >= SPLITS*H*(D+2) elements (preallocated -> graph safe)
    const int64_t D = K.size(-1), L = K.size(0), H = q.numel() / D;
    TORCH_CHECK(H == 8, "decode_attn_split: compiled for 8 query heads");
    TORCH_CHECK(work.dtype() == torch::kFloat32 && work.numel() >= ATTN_SPLITS * H * (D + 2));
    // chunk sized for the max possible key range so the grid stays static: keys <= window (or L)
    const int chunk = 0;  // computed in-kernel from the device-side position
    auto out = torch::empty({H, D}, q.options());
    float* acc = work.data_ptr<float>();
    float* ml = acc + ATTN_SPLITS * H * D;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (D == 256) {
        decode_attn_split_kernel<256, 8><<<ATTN_SPLITS, 256, 0, stream>>>((const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)K.data_ptr(), (const __nv_bfloat16*)V.data_ptr(), acc, ml, (const int64_t*)pos.data_ptr(), (int)window, chunk);
        decode_attn_merge_kernel<256, 8><<<H, 256, 0, stream>>>(acc, ml, (__nv_bfloat16*)out.data_ptr(), ATTN_SPLITS);
    } else if (D == 512) {
        decode_attn_split_kernel<512, 8><<<ATTN_SPLITS, 256, 0, stream>>>((const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)K.data_ptr(), (const __nv_bfloat16*)V.data_ptr(), acc, ml, (const int64_t*)pos.data_ptr(), (int)window, chunk);
        decode_attn_merge_kernel<512, 8><<<H, 256, 0, stream>>>(acc, ml, (__nv_bfloat16*)out.data_ptr(), ATTN_SPLITS);
    } else TORCH_CHECK(false, "unsupported head_dim");
    return out;
}

torch::Tensor decode_attn(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor pos, int64_t window) {
    TORCH_CHECK(q.dtype() == torch::kBFloat16 && K.dtype() == torch::kBFloat16 && V.dtype() == torch::kBFloat16);
    TORCH_CHECK(q.is_contiguous() && K.is_contiguous() && V.is_contiguous());
    TORCH_CHECK(pos.dtype() == torch::kInt64 && pos.is_cuda());
    const int64_t D = K.size(-1), L = K.size(0);
    const int64_t H = q.numel() / D;
    auto out = torch::empty({H, D}, q.options());
    const size_t smem = (size_t)L * sizeof(float);
    TORCH_CHECK(smem <= 96 * 1024, "KV length too large for decode_attn");
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kern) {
        if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kern<<<H, 256, smem, stream>>>((const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)K.data_ptr(),
                                       (const __nv_bfloat16*)V.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                                       (const int64_t*)pos.data_ptr(), (int)window);
    };
    if (D == 256) launch(decode_attn_kernel<256>);
    else if (D == 512) launch(decode_attn_kernel<512>);
    else TORCH_CHECK(false, "decode_attn: unsupported head_dim ", D);
    return out;
}

static void check_w(const torch::Tensor& qw, const torch::Tensor& sz, int64_t K) {
    TORCH_CHECK(qw.is_cuda() && qw.dtype() == torch::kInt32 && qw.is_contiguous(), "qweight must be cuda int32 contiguous");
    TORCH_CHECK(sz.is_cuda() && sz.dtype() == torch::kFloat16 && sz.is_contiguous(), "sz must be cuda fp16 contiguous");
    TORCH_CHECK(K % GROUP == 0, "K must be a multiple of 64");
    TORCH_CHECK(qw.size(1) * 8 == K, "qweight shape mismatch");
}

static constexpr int ROWS = 2;

torch::Tensor gemv_w4(torch::Tensor x, torch::Tensor qw, torch::Tensor sz, int64_t rows) {
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t K = x.size(-1), N = qw.size(0);
    check_w(qw, sz, K);
    const int64_t M = x.numel() / K;
    auto sizes = x.sizes().vec(); sizes.back() = N;
    auto y = torch::empty(sizes, x.options());
    if (rows <= 0) rows = 2;
    const int warps = (N + rows - 1) / rows;
    dim3 grid((warps * WARP + 255) / 256, M);
    auto st = at::cuda::getCurrentCUDAStream();
    auto args = std::make_tuple((const __nv_bfloat16*)x.data_ptr(), (const uint32_t*)qw.data_ptr(), (const half2*)sz.data_ptr(), (__nv_bfloat16*)y.data_ptr());
    if (rows == 1) gemv_w4_kernel<1><<<grid, 256, 0, st>>>(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args), N, K);
    else if (rows == 2) gemv_w4_kernel<2><<<grid, 256, 0, st>>>(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args), N, K);
    else gemv_w4_kernel<4><<<grid, 256, 0, st>>>(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args), N, K);
    return y;
}

torch::Tensor gemv_w4_geglu(torch::Tensor x, torch::Tensor qg, torch::Tensor szg, torch::Tensor qu, torch::Tensor szu) {
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t K = x.size(-1), N = qg.size(0);
    check_w(qg, szg, K); check_w(qu, szu, K);
    const int64_t M = x.numel() / K;
    auto sizes = x.sizes().vec(); sizes.back() = N;
    auto y = torch::empty(sizes, x.options());
    const int warps = (N + ROWS - 1) / ROWS;
    dim3 grid((warps * WARP + 255) / 256, M);
    gemv_w4_geglu_kernel<ROWS><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const uint32_t*)qg.data_ptr(), (const half2*)szg.data_ptr(),
        (const uint32_t*)qu.data_ptr(), (const half2*)szu.data_ptr(), (__nv_bfloat16*)y.data_ptr(), N, K);
    return y;
}

torch::Tensor dequant_w4(torch::Tensor qw, torch::Tensor sz, torch::Tensor out) {
    const int64_t N = qw.size(0), K = qw.size(1) * 8;
    check_w(qw, sz, K);
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.numel() >= N * K);
    const size_t words = (size_t)N * (K / 8);
    int blocks = (int)std::min<size_t>((words + 255) / 256, 65535);
    dequant_w4_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint32_t*)qw.data_ptr(), (const half2*)sz.data_ptr(), (__nv_bfloat16*)out.data_ptr(), N, K);
    return out.view({N, K});
}

torch::Tensor rmsnorm(torch::Tensor x, c10::optional<torch::Tensor> w, c10::optional<torch::Tensor> residual, double eps) {
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t H = x.size(-1), rows = x.numel() / H;
    auto out = torch::empty_like(x);
    const __nv_bfloat16* wp = w.has_value() ? (const __nv_bfloat16*)w->data_ptr() : nullptr;
    const __nv_bfloat16* rp = residual.has_value() ? (const __nv_bfloat16*)residual->data_ptr() : nullptr;
    int threads = H >= 1024 ? 512 : 128;
    rmsnorm_kernel<<<rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), wp, rp, (__nv_bfloat16*)out.data_ptr(), H, (float)eps);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemv_w4", &gemv_w4, "int4 x bf16 GEMV (decode)", py::arg("x"), py::arg("qw"), py::arg("sz"), py::arg("rows") = 0);
    m.def("gemv_w4_geglu", &gemv_w4_geglu, "fused gelu(Wg x) * (Wu x), int4 weights");
    m.def("dequant_w4", &dequant_w4, "int4 -> bf16 dequantize into buffer");
    m.def("rmsnorm", &rmsnorm, "fused fp32 RMSNorm (+residual)");
    m.def("qkv_post", &qkv_post, "fused q/k/v RMSNorm + RoPE + KV-cache write (decode)");
    m.def("decode_attn_split", &decode_attn_split, "flash-decoding split-K attention, all heads per block");
    m.def("decode_attn", &decode_attn, "graph-safe single-token attention (GQA, sliding window)");
}
