"""CUDA-graph decode loop for Gemma 4 (text decoder), replacing HF `generate` after prefill.

HF's per-token Python overhead (~35 ms/token across 35 layers) dwarfs the actual GPU work
(~5 ms: int4 weight stream + attention). Here one decode step runs on static buffers:
  - static KV buffers per KV-producing layer (KV-shared layers read their producer's buffer)
  - position lives on the device -> `decode_attn` kernel picks the valid key range itself
  - the whole 35-layer step + LM head + argmax is captured once into a CUDA graph and replayed.
Only the two embedding-row gathers (memory-mapped tables) and one int copy happen on the CPU per token.
"""
from __future__ import annotations

import torch

from .kernels import ext


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


class FastDecoder:
    def __init__(self, model, max_len: int = 4096):
        self.model = model
        self.lm = lm = model.model.language_model
        cfg = lm.config
        self.cfg = cfg
        dev = next(model.lm_head.buffers()).device
        self.dev = dev
        self.max_len = max_len
        self.n_layers = cfg.num_hidden_layers
        modes = cfg.kv_sharing_modes
        store = {cfg.layer_types[i]: i for i, m in enumerate(modes) if m == "store"}
        self.src, self.kv = [], {}
        for i, layer in enumerate(lm.layers[: self.n_layers]):
            a = layer.self_attn
            if a.is_kv_shared_layer:
                self.src.append(store[cfg.layer_types[i]])
            else:
                self.src.append(i)
                self.kv[i] = (torch.zeros(max_len, a.head_dim, dtype=torch.bfloat16, device=dev),
                              torch.zeros(max_len, a.head_dim, dtype=torch.bfloat16, device=dev))
        # fused QKV int4 weights (one GEMV instead of three) for KV-producing layers
        self.qkv = {}
        for i, layer in enumerate(lm.layers[: self.n_layers]):
            a = layer.self_attn
            if not a.is_kv_shared_layer:
                ps = [a.q_proj, a.k_proj, a.v_proj]
                self.qkv[i] = (torch.cat([m.qweight for m in ps]).contiguous(), torch.cat([m.sz for m in ps]).contiguous())
        rot = lm.rotary_emb
        self.inv_freq = {}
        for t in set(cfg.layer_types):
            assert float(getattr(rot, f"{t}_attention_scaling")) == 1.0
            self.inv_freq[t] = getattr(rot, f"{t}_inv_freq").float().contiguous()
        max_d = max(l.self_attn.head_dim for l in lm.layers[: self.n_layers])
        self.attn_work = torch.empty(32 * cfg.num_attention_heads * (max_d + 2), dtype=torch.float32, device=dev)
        H = cfg.hidden_size
        self.emb = torch.zeros(1, 1, H, dtype=torch.bfloat16, device=dev)
        self.ple = torch.zeros(1, 1, self.n_layers, cfg.hidden_size_per_layer_input, dtype=torch.bfloat16, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos_host = torch.zeros(1, dtype=torch.long).pin_memory()
        self.out_tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.graph = None
        self.eos = set()

    # ------------------------------------------------------------------ prefill hand-off
    def load_cache(self, cache, prompt_len: int):
        """Copy K/V for the prompt from an HF cache into the static buffers."""
        assert prompt_len < self.max_len
        for i, (K, V) in self.kv.items():
            layer = cache.layers[i]
            k, v = layer.keys[0, 0], layer.values[0, 0]  # [n, D] (1 kv head)
            n = k.shape[0]
            K[prompt_len - n: prompt_len].copy_(k)
            V[prompt_len - n: prompt_len].copy_(v)

    # ------------------------------------------------------------------ one decode step (graph body)
    def _step(self):
        lm, cfg = self.lm, self.cfg
        h = self.emb
        pli = lm.project_per_layer_inputs(h, self.ple)
        E = ext()
        nh = cfg.num_attention_heads
        for i, layer in enumerate(lm.layers[: self.n_layers]):
            a = layer.self_attn
            D = a.head_dim
            inv_freq = self.inv_freq[cfg.layer_types[i]]
            x = layer.input_layernorm(h)
            if a.is_kv_shared_layer:
                q = E.qkv_post(a.q_proj(x).view(-1), a.q_norm.weight, None, inv_freq, self.pos, None, None, nh, D, a.q_norm.eps)
            else:
                qw, sz = self.qkv[i]
                K, V = self.kv[i]
                qkv = E.gemv_w4(x.view(1, -1), qw, sz)
                q = E.qkv_post(qkv.view(-1), a.q_norm.weight, a.k_norm.weight, inv_freq, self.pos, K, V, nh, D, a.q_norm.eps)
            K, V = self.kv[self.src[i]]
            o = E.decode_attn_split(q, K, V, self.pos, a.sliding_window or 0, self.attn_work)
            o = a.o_proj(o.view(1, 1, -1))
            h = h + layer.post_attention_layernorm(o)
            r = h
            x = layer.mlp(layer.pre_feedforward_layernorm(h))
            h = r + layer.post_feedforward_layernorm(x)
            r = h
            x = layer.act_fn(layer.per_layer_input_gate(h)) * pli[:, :, i, :]
            h = r + layer.post_per_layer_input_norm(layer.per_layer_projection(x))
            h = h * layer.layer_scalar
        h = lm.norm(h)
        logits = self.model.lm_head(h)  # softcap is monotonic -> irrelevant for greedy argmax
        self.out_tok.copy_(logits.view(-1).argmax())

    def capture(self):
        """Warm up and capture the decode step into a CUDA graph (call once, after load)."""
        self.pos.fill_(1)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self._step()
        torch.cuda.synchronize()
        for K, V in self.kv.values():
            K.zero_(); V.zero_()

    # ------------------------------------------------------------------ decode loop
    @torch.inference_mode()
    def decode(self, first_token: int, prompt_len: int, max_new_tokens: int, eos: set[int]):
        lm = self.lm
        tokens = [first_token]
        tok = first_token
        p = prompt_len
        ids = torch.empty(1, 1, dtype=torch.long)
        while len(tokens) < max_new_tokens and tok not in eos and p < self.max_len - 1:
            ids[0, 0] = tok
            self.emb.copy_(lm.embed_tokens(ids), non_blocking=True)
            self.ple.copy_(lm.embed_tokens_per_layer(ids).view(self.ple.shape), non_blocking=True)
            self.pos_host[0] = p
            self.pos.copy_(self.pos_host, non_blocking=True)
            if self.graph is not None:
                self.graph.replay()
            else:
                self._step()
            tok = int(self.out_tok.item())
            tokens.append(tok)
            p += 1
        return tokens
