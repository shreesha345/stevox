"""Gemma 4 E2B audio->instruction engine, fitted to an 8 GB laptop GPU.

Memory plan (bf16 checkpoint is 10.2 GB; ~3.5 GB VRAM is typically free on this laptop):
  GPU  : int4 (g64) decoder linears + int4 tied LM head  (~1.1 GB)
         audio encoder + projector in bf16               (~0.6 GB)
         norms, KV cache, activations                    (small)
  DISK : per-layer embedding table (262144 x 8960 bf16 = 4.7 GB) and the input embedding
         table (0.8 GB) are memory-mapped straight from model.safetensors. Each token reads
         one row (17.5 KB / 3 KB), so RAM stays low and the OS page cache keeps hot rows.
  never: vision tower (not built).

First run quantizes and writes a cache file (models/stevox-gemma4-e2b-w4.safetensors);
later runs load only the ~1.7 GB of GPU tensors.
"""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .quant import W4Linear, quantize_w4, GEMV_MAX_M
from .kernels import ext

CACHE_VERSION = "w4g64-v1"


# --------------------------------------------------------------------------- mmap embeddings
def _safetensors_index(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


class _RowView:
    """Supports `.weight[idx, :]` / `.weight[idx]` reads used inside transformers' Gemma4Model."""

    def __init__(self, emb):
        self.emb = emb
        self.shape = (emb.num_embeddings, emb.embedding_dim)
        self.dtype = torch.bfloat16

    @property
    def device(self):
        return self.emb.device

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = idx[0]
        ids = torch.as_tensor(idx).reshape(-1)
        rows = self.emb.lookup(ids, scale=False)
        return rows[0] if np.ndim(idx) == 0 else rows


class MmapEmbedding(nn.Module):
    """Embedding table that lives on disk (np.memmap of the safetensors file)."""

    def __init__(self, file: Path, key: str, scale: float, device="cuda"):
        super().__init__()
        header, base = _safetensors_index(file)
        meta = header[key]
        assert meta["dtype"] == "BF16", meta
        self.num_embeddings, self.embedding_dim = meta["shape"]
        start, end = meta["data_offsets"]
        self.table = np.memmap(file, dtype=np.uint16, mode="r", offset=base + start,
                               shape=(self.num_embeddings, self.embedding_dim))
        self.scale = scale
        self.device = torch.device(device)
        self.weight = _RowView(self)
        self.scalar_embed_scale = scale

    def lookup(self, ids: torch.Tensor, scale=True) -> torch.Tensor:
        if ids.numel() == 1:  # decode fast path: one row, no unique/gather
            row = torch.from_numpy(np.array(self.table[int(ids.reshape(-1)[0])])).view(torch.bfloat16)
            row = row.to(self.device, non_blocking=False).view(1, -1)
            if scale:
                row = row * torch.tensor(self.scale, dtype=torch.bfloat16, device=self.device)
            return row
        flat = ids.reshape(-1).cpu().numpy()
        uniq, inv = np.unique(flat, return_inverse=True)       # audio placeholders collapse to 1 row
        rows = torch.from_numpy(np.ascontiguousarray(self.table[uniq])).view(torch.bfloat16)
        rows = rows.to(self.device)
        out = rows[torch.from_numpy(inv).to(self.device)]
        if scale:
            out = out * torch.tensor(self.scale, dtype=torch.bfloat16, device=self.device)
        return out

    def forward(self, input_ids):
        return self.lookup(input_ids).view(*input_ids.shape, self.embedding_dim)


# --------------------------------------------------------------------------- kernel patches
def _patch_rmsnorm(cls):
    orig = cls.forward

    def forward(self, x):
        if x.is_cuda and x.dtype == torch.bfloat16 and x.shape[-1] <= 16384:
            w = self.weight if self.with_scale else None
            if w is not None and w.dtype != torch.bfloat16:
                return orig(self, x)
            return ext().rmsnorm(x.contiguous(), w, None, self.eps)
        return orig(self, x)

    cls.forward = forward


def _patch_mlp(cls):
    orig = cls.forward

    def forward(self, x):
        g, u = self.gate_proj, self.up_proj
        if isinstance(g, W4Linear) and x.numel() // g.in_features <= GEMV_MAX_M and x.dtype == torch.bfloat16:
            h = ext().gemv_w4_geglu(x.contiguous(), g.qweight, g.sz, u.qweight, u.sz)
            return self.down_proj(h)
        return orig(self, x)

    cls.forward = forward


# --------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, model_dir: str | Path, device: str = "cuda", cache: str | Path | None = None, verbose=True,
                 fast: bool = True, embeddings: str | Path | None = None):
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.gemma4 import modeling_gemma4 as mg

        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.verbose = verbose
        t0 = time.perf_counter()
        st_file = self.model_dir / "model.safetensors"
        packaged = self.model_dir / "stevox-w4.safetensors"   # int4 package (fine-tuned model from Hugging Face)
        if not st_file.exists() and packaged.exists():
            # the package holds only the int4 weights; the big embedding tables are the original model's
            st_file = Path(embeddings) if embeddings else self.model_dir.parent / "gemma-4-E2B-it" / "model.safetensors"
            if not st_file.exists():
                raise FileNotFoundError(f"{st_file} is needed for the embeddings: run setup.bat first")
            cache = cache or packaged
        if not cache:
            # keep the original name for the base model (existing installs); other model folders get their own cache
            name = "stevox-gemma4-e2b-w4" if self.model_dir.name == "gemma-4-E2B-it" else f"stevox-{self.model_dir.name}-w4"
            cache = self.model_dir.parent / f"{name}.safetensors"
        cache = Path(cache)

        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        config = AutoConfig.from_pretrained(self.model_dir)
        config.text_config._attn_implementation = "sdpa"
        config.audio_config._attn_implementation = "eager"  # audio tower has no SDPA path
        tc = config.text_config

        _patch_rmsnorm(mg.Gemma4RMSNorm)
        _patch_mlp(mg.Gemma4TextMLP)

        with torch.device("meta"):
            model = mg.Gemma4ForConditionalGeneration(config)
        inner = model.model
        lm = inner.language_model
        # drop vision entirely
        inner.vision_tower = None
        if hasattr(inner, "embed_vision"):
            inner.embed_vision = None

        # find checkpoint key prefixes
        header, _ = _safetensors_index(st_file)
        keys = [k for k in header if k != "__metadata__"]
        def find(suffix):
            m = [k for k in keys if k.endswith(suffix)]
            assert len(m) == 1, (suffix, m[:5])
            return m[0]
        emb_key = find("language_model.embed_tokens.weight")
        ple_key = find("language_model.embed_tokens_per_layer.weight")
        prefix = emb_key[: -len("language_model.embed_tokens.weight")]  # e.g. "model."

        # disk-resident embeddings
        lm.embed_tokens = MmapEmbedding(st_file, emb_key, tc.hidden_size ** 0.5, device)
        lm.embed_tokens_per_layer = MmapEmbedding(st_file, ple_key, tc.hidden_size_per_layer_input ** 0.5, device)

        # replace text linears with W4 placeholders (shapes known from config)
        targets = {}
        for name, mod in lm.named_modules():
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Linear):
                    full = f"{name}.{cname}" if name else cname
                    targets[full] = (mod, cname, child.in_features, child.out_features)
        model._tied_weights_keys = {}
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False
            tc.tie_word_embeddings = False

        cache_ok = cache.exists() and self._cache_version(cache) == CACHE_VERSION
        if cache_ok:
            self._log(f"loading quantized cache {cache.name}")
            from safetensors.torch import load_file
            sd = load_file(str(cache), device=str(self.device))
            for full, (mod, cname, k, n) in targets.items():
                setattr(mod, cname, W4Linear(sd.pop(f"q.{full}.qweight"), sd.pop(f"q.{full}.sz"), k, n))
            model.lm_head = W4Linear(sd.pop("q.lm_head.qweight"), sd.pop("q.lm_head.sz"), tc.hidden_size, tc.vocab_size)
            missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        else:
            self._log("first run: quantizing to int4 (one-time, ~1-2 min)")
            from safetensors import safe_open
            save = {}
            with safe_open(str(st_file), framework="pt", device="cpu") as f:
                for full, (mod, cname, k, n) in targets.items():
                    w = f.get_tensor(f"{prefix}language_model.{full}.weight")
                    lin = self._quant_chunked(w)
                    setattr(mod, cname, W4Linear(*lin, k, n))
                    save[f"q.{full}.qweight"], save[f"q.{full}.sz"] = lin
                # tied lm_head from embeddings, quantized in row chunks
                lin = self._quant_chunked(f.get_tensor(emb_key))
                model.lm_head = W4Linear(*lin, tc.hidden_size, tc.vocab_size)
                save["q.lm_head.qweight"], save["q.lm_head.sz"] = lin
                # everything else that's still on meta (audio tower, norms, projector, scalars)
                rest = {}
                for pname, t in list(model.state_dict(keep_vars=True).items()):
                    if not t.is_meta:
                        continue
                    ck = prefix + pname[len("model."):] if pname.startswith("model.") else pname
                    if ck in header:
                        dt = torch.bfloat16 if t.dtype.is_floating_point else t.dtype
                        rest[pname] = f.get_tensor(ck).to(self.device, dt)
                missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)
                save.update({k: v.contiguous() for k, v in rest.items()})
            from safetensors.torch import save_file
            save_file(save, str(cache), metadata={"stevox": CACHE_VERSION})
            self._log(f"wrote cache {cache} ({cache.stat().st_size / 2**30:.2f} GB)")

        self._fix_meta(model, mg)
        model.eval()
        self.model = model
        self.tok = self.processor.tokenizer
        gc = model.generation_config
        eos = gc.eos_token_id if gc.eos_token_id is not None else config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.fast = None
        if fast:
            from .fastdecode import FastDecoder
            self.fast = FastDecoder(model)
            self.fast.capture()
        torch.cuda.synchronize()
        self._log(f"ready in {time.perf_counter() - t0:.1f}s | VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    # ---------------------------------------------------------------- helpers
    def _log(self, msg):
        if self.verbose:
            print(f"[stevox] {msg}", flush=True)

    @staticmethod
    def _cache_version(path):
        from safetensors import safe_open
        with safe_open(str(path), framework="pt") as f:
            return (f.metadata() or {}).get("stevox")

    def _quant_chunked(self, w: torch.Tensor, rows=16384):
        qs, ss = [], []
        for i in range(0, w.shape[0], rows):
            q, s = quantize_w4(w[i:i + rows].to(self.device))
            qs.append(q); ss.append(s)
        return torch.cat(qs).contiguous(), torch.cat(ss).contiguous()

    def _fix_meta(self, model, mg):
        """Materialize non-persistent buffers (rope freqs, scales) that are not in the checkpoint."""
        for name, mod in list(model.named_modules()):
            metas = [n for n, b in list(mod.named_buffers(recurse=False)) + list(mod.named_parameters(recurse=False)) if b.is_meta]
            if not metas:
                continue
            if isinstance(mod, mg.Gemma4TextRotaryEmbedding):
                parent_name, _, attr = name.rpartition(".")
                setattr(model.get_submodule(parent_name), attr, mg.Gemma4TextRotaryEmbedding(mod.config, device=self.device))
                continue
            # buffers only: materialize then run the model's own initializer for this module
            loaded = [n for n, p in mod.named_parameters(recurse=False) if not p.is_meta]
            saved = {n: getattr(mod, n).detach().clone() for n in loaded}
            mod.to_empty(device=self.device, recurse=False)
            model._init_weights(mod)
            for n, v in saved.items():
                getattr(mod, n).data.copy_(v)
            still = [n for n in metas if getattr(mod, n).is_meta]
            assert not still, (name, still)
        leftovers = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        assert not leftovers, leftovers[:10]

    # ---------------------------------------------------------------- inference
    @torch.inference_mode()
    def generate(self, audio: np.ndarray, system: str, instruction: str, max_new_tokens=256, context: str | None = None):
        """audio: float32 mono 16 kHz in [-1, 1], <= 30 s. Returns (text, stats)."""
        from ..prompts import build_messages
        messages = build_messages(audio, system, instruction, context)
        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )
        inputs = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
        n_in = inputs["input_ids"].shape[-1]
        t1 = time.perf_counter()
        if self.fast is not None and n_in + max_new_tokens < self.fast.max_len:
            out = self.model(**inputs, use_cache=True, logits_to_keep=1)
            first = int(out.logits[0, -1].argmax())
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t1
            cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            self.fast.load_cache(cache, n_in)
            del out, cache
            toks = self.fast.decode(first, n_in, max_new_tokens, self.eos)
            new = torch.tensor(toks)
        else:
            streamer = _FirstTokenTimer()
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer)
            torch.cuda.synchronize()
            new = out[0, n_in:]
            ttft = (streamer.first - t1) if streamer.first else (time.perf_counter() - t1)
        t2 = time.perf_counter()
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        n_out = int(new.shape[0])
        stats = dict(prompt_tokens=n_in, new_tokens=n_out, preprocess_s=t1 - t0, ttft_s=ttft,
                     decode_tok_s=(n_out - 1) / max(t2 - t1 - ttft, 1e-6), total_s=t2 - t0)
        return text, stats

    @torch.inference_mode()
    def generate_text(self, system: str, prompt: str, max_new_tokens=256):
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


class _FirstTokenTimer:
    def __init__(self):
        self.first = None
        self.calls = 0

    def put(self, value):
        self.calls += 1
        if self.calls == 2 and self.first is None:  # first call is the prompt
            torch.cuda.synchronize()
            self.first = time.perf_counter()

    def end(self):
        pass
