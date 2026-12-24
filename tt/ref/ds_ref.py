#!/usr/bin/env python3
"""Ref A'-DS: a float32 CPU forward of DeepSeek-V4.1-Flash-1017 from Strata's GGUF pack (the official 2.00 bpw "IQ2_XXS" set and its
IQ4_NL Engram table), the oracle the Tenstorrent engine is checked against (milestone Q-D, phase D1; docs/tt/deepseek-lab.md "D1").

    ds_ref.py [--pack DIR] [--engram FILE] [--act-quant model|explicit|off] [--weights pack|device --resident PLAN] [--layers N] \\
        [--expert-cache-gb 40] \\
        generate --prompt TEXT [--chat | --think] [--max-new N]
    ds_ref.py [...] logits --ids FILE --out FILE.jsonl [--topk 20] [--dump FILE.pt --dump-positions 4]
    ds_ref.py [...] check [--out FILE.json]        (dequantize one expert and one dense tensor of each type; no forward)
    ds_ref.py [...] gsm8k --test test.jsonl --out FILE.jsonl [--n 10] [--max-new 512] [--think]
    ds_ref.py [...] streams --prompts PROMPTS.jsonl --out FILE.jsonl [--max-new 96]   (greedy streams; ds_compare.py scores them)

The math is DeepSeek's inference/model.py (text only), re-implemented here, never imported; model.py:LINE below cites the downloaded file
(sha256 e5decd76...). Its kernels (kernel.py: act_quant, fp4_act_quant, hc_split_sinkhorn, sparse_attn) and the Engram hash
(engram.py) follow Strata's ports tools/dsv41/ref.py and tools/dsv41/engram_hash.py; DeepSeek's own kernel.py and engram.py, fetched
later from the same revision, were reviewed against this file and match on the text path (docs/tt/deepseek-lab.md, "D1").

- Weights: the pack's GGUF shards (ne[0] fastest, so a matrix with ne=[in, out] is the torch [out, in] of model.py; no transposes).
  Dense tensors are dequantized to float32 once per layer and kept; routed experts are read one expert at a time (one contiguous range of
  the [in, out, 384] tensor) into an LRU cache bounded by --expert-cache-gb; Engram rows (IQ4_NL, 256 values) are read on demand.
- Activations are float32 between ops (model.py keeps BF16 there; not simulated). `--act-quant model` (default) simulates every FP8 / FP4
  activation rounding model.py makes: the FP8 input of each GEMM whose weight model.py stores in FP8 or FP4 (linear(), model.py:186-205)
  and the explicit in-place act_quant / fp4_act_quant calls (window KV, compressed KV, index keys and queries, the attention output before
  wo_a). `explicit` keeps only the explicit calls (what Strata's tools/dsv41/ref.py does); `off` none.
- `--weights device --resident PLAN` (Q-D D3): the weights the device engine holds, the judge of its gates. Quantized matrices (dense,
  shared experts, Engram wkv, head) are rounded by tt-lab's BFP8 qstrip packer; F32 / BF16 tensors stay as they are (device_form());
  the plan's resident routed experts (tt/tools/ds41_plan.py) are BFP4-rounded and every other expert keeps the pack's values, as the
  host CPU lane computes those. The embedding rows stay float32 (the host sends them).
- State: prefill (start_pos 0, any length) then one token a step (start_pos > 0), as model.py; window ring, compressor partial groups,
  compressed KV and index keys are kept per sequence, so prefill-then-decode and one token at a time give the same logits.

Run with the tt-metal Python (torch, tokenizers), no chips and the job cores:
    TT_VISIBLE_DEVICES= nice -n 19 taskset -c 1-7,9-15 <tt-metal>/python_env/bin/python tt/ref/ds_ref.py ...
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import dequant  # noqa: E402
import gguf_header as gh  # noqa: E402
import paths  # noqa: E402

ARCH = "deepseek41"
PACK_DIR = paths.DATA / "packs" / "ista-dsv41-flash-1017-gsq-rco"
ORIG_DIR = paths.DATA / "packs" / "deepseek-dsv41-flash-1017-orig"      # config.json, tokenizer.json, inference/model.py (read as text)
ENGRAM_FILE = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
FP8_MAX, FP4_MAX = 448.0, 6.0
ACT_QUANT_MODES = ("model", "explicit", "off")
EXPERT_FORMS = ("pack", "bfp4")      # bfp4: each routed expert as tt-lab's BFP4 packer would store it (path A of Q-D D2), see --experts
WEIGHT_FORMS = ("pack", "device")    # device: the weights the Q-D engine holds (D3), see --weights and device_form()
DEVICE_KEEP_TYPES = ("F32", "BF16")  # pack types the device stores as they are


def device_form(type_name: str, shape) -> str:
    """How the Q-D engine (path A, D3) stores a non-expert tensor of the pack: 'keep' (F32 / BF16 tensors and every 1-D tensor, as the
    pack holds them) or 'bfp8' (any quantized matrix: tt-lab's BFP8 qstrip packer, 7 magnitude bits, one exponent per 16 input values
    of an output row, fed the pack's float32 values). The converter (tt/lab/convert/convert_ds41.py) uses this same rule."""
    return "keep" if type_name in DEVICE_KEEP_TYPES or len(shape) < 2 else "bfp8"


# ------------------------------------------------------------------------------------------------ geometry
@dataclasses.dataclass
class DsConfig:
    """model.py's ModelArgs (text part) under short names. Defaults are the released model; from_gguf reads the pack's metadata."""
    vocab: int = 129280
    dim: int = 5120
    n_layers: int = 40
    n_heads: int = 64
    head_dim: int = 512                   # K = V latent width
    rope_dim: int = 64                    # RoPE on the last rope_dim values of q, kv, the latent, index q / k
    q_lora: int = 1280
    o_lora: int = 1024
    o_groups: int = 8
    n_experts: int = 384
    topk: int = 6
    moe_inter: int = 2304
    route_scale: float = 1.5
    norm_topk: bool = True
    window: int = 128
    compress_ratios: tuple = ()           # one per layer (MTP entries past n_layers are ignored)
    kv_sources: tuple = ()                # layers that own a compressor (and, if index sources, the index keys)
    index_sources: tuple = ()             # layers that run an indexer
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 512
    cand_source: int = 20                 # candidate_source_layer (< 0: off)
    cand_blocks: int = 2048
    cand_block: int = 8
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    orig_ctx: int = 65536                 # YaRN original_seq_len (compressed layers only)
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    eps: float = 1e-20                    # every RMSNorm, hc_mixes and the Engram gate (model.py norm_eps; the final norm too)
    hc: int = 4
    hc_iters: int = 20
    hc_eps: float = 1e-6
    swiglu_exp: tuple = ()                # per layer clamp of the routed experts (GGUF swiglu_clamp_exp; model.py: one swiglu_limit)
    swiglu_shexp: tuple = ()              # per layer clamp of the shared expert (GGUF swiglu_clamp_shexp)
    engram_layers: tuple = ()
    engram_rows: tuple = ()
    engram_ngram: int = 4
    engram_heads: int = 8
    engram_dim: int = 256
    engram_pad_id: int = 2
    bos: int = 0
    eos: int = 1

    @property
    def engram_cols(self) -> int:
        return (self.engram_ngram - 1) * self.engram_heads

    @classmethod
    def from_gguf(cls, kv: dict, vocab: int) -> "DsConfig":
        def g(*keys):
            for k in keys:
                key = f"{ARCH}.{k}"
                if key in kv:
                    return kv[key]
            raise KeyError("GGUF metadata has no " + " / ".join(f"{ARCH}.{k}" for k in keys))
        n_layers = int(g("block_count"))
        sf_key, gf_key = f"{ARCH}.expert_scoring_func", f"{ARCH}.expert_gating_func"
        if sf_key in kv:
            if kv[sf_key] != "sqrtsoftplus":
                raise ValueError(f"expert_scoring_func {kv[sf_key]!r}: only sqrtsoftplus is implemented")
        elif gf_key in kv:
            gf = kv[gf_key]
            if isinstance(gf, bool) or gf not in (4, "sqrtsoftplus"):
                raise ValueError(f"expert_gating_func {gf!r}: only 4 / sqrtsoftplus is implemented")
        else:
            raise KeyError(f"GGUF metadata has no {sf_key} / {gf_key}")
        engram_layers = tuple(int(x) for x in g("engram.layer_ids", "ple.layers", "engram.layers", "engram_layer_ids"))
        engram_ngram = int(g("engram_max_ngram_size", "ple.ngram_size", "engram.max_ngram_size"))
        engram_heads = int(g("engram_n_heads", "ple.heads_per_ngram", "engram.head_count", "engram.n_heads"))
        engram_dim = int(g("engram_head_dim", "embedding_length_per_layer_input", "engram.head_dim", "engram.key_length"))
        engram_pad_id = int(g("engram_pad_token_id", "engram.pad_token_id", "engram.pad_id"))
        if f"{ARCH}.engram.num_embeddings" in kv:
            engram_rows = tuple(int(x) for x in kv[f"{ARCH}.engram.num_embeddings"])
        else:
            offs = [int(x) for x in g("ple.head_offsets")]
            sizes = [int(x) for x in g("ple.head_vocab_sizes")]
            cols = (engram_ngram - 1) * engram_heads
            if len(offs) != len(engram_layers) * cols or len(sizes) != len(offs):
                raise ValueError(f"ple: {len(offs)} head_offsets, {len(sizes)} head_vocab_sizes for "
                                 f"{len(engram_layers)} layers x {cols} columns")
            engram_rows = tuple(
                offs[(i + 1) * cols - 1] + sizes[(i + 1) * cols - 1] - offs[i * cols] if cols else 0
                for i in range(len(engram_layers))
            )
        cfg = cls(
            vocab=vocab, dim=int(g("embedding_length")), n_layers=n_layers, n_heads=int(g("attention.head_count")),
            head_dim=int(g("attention.key_length")), rope_dim=int(g("rope.dimension_count")), q_lora=int(g("attention.q_lora_rank")),
            o_lora=int(g("attention.output_lora_rank")), o_groups=int(g("attention.output_group_count")),
            n_experts=int(g("expert_count")), topk=int(g("expert_used_count")), moe_inter=int(g("expert_feed_forward_length")),
            route_scale=float(g("expert_weights_scale")), norm_topk=bool(g("expert_weights_norm")),
            window=int(g("attention.sliding_window")),
            compress_ratios=tuple(int(x) for x in g("attention.compress_ratios")),
            kv_sources=tuple(int(x) for x in g("kv_source_layer_ids", "attention.kv_source_layers")),
            index_sources=tuple(int(x) for x in g("index_source_layer_ids", "attention.indexer.source_layers")),
            index_heads=int(g("attention.indexer.head_count")), index_dim=int(g("attention.indexer.key_length")),
            index_topk=int(g("attention.indexer.top_k")),
            cand_source=int(g("attention.candidate_source_layer_id", "attention.indexer.candidate_source_layer")),
            cand_blocks=int(g("attention.candidate_topk_blocks", "attention.indexer.candidate_top_k_blocks")),
            cand_block=int(g("attention.candidate_block_size", "attention.indexer.candidate_block_size")),
            rope_theta=float(g("rope.freq_base")), compress_rope_theta=float(g("attention.compress_rope_freq_base")),
            orig_ctx=int(g("rope.scaling.original_context_length")), rope_factor=float(g("rope.scaling.factor")),
            beta_fast=float(g("rope.scaling.yarn_beta_fast")), beta_slow=float(g("rope.scaling.yarn_beta_slow")),
            eps=float(g("attention.layer_norm_rms_epsilon")), hc=int(g("hyper_connection.count")),
            hc_iters=int(g("hyper_connection.sinkhorn_iterations")), hc_eps=float(g("hyper_connection.epsilon")),
            swiglu_exp=tuple(float(x) for x in g("swiglu_clamp_exp")), swiglu_shexp=tuple(float(x) for x in g("swiglu_clamp_shexp")),
            engram_layers=engram_layers, engram_rows=engram_rows,
            engram_ngram=engram_ngram, engram_heads=engram_heads, engram_dim=engram_dim,
            engram_pad_id=engram_pad_id, bos=int(kv.get("tokenizer.ggml.bos_token_id", 0)),
            eos=int(kv.get("tokenizer.ggml.eos_token_id", 1)))
        if len(cfg.swiglu_exp) < n_layers or len(cfg.swiglu_shexp) < n_layers or len(cfg.compress_ratios) < n_layers:
            raise ValueError("per-layer metadata arrays are shorter than block_count")
        return cfg

    def check_against_hf(self, text: dict) -> list[str]:
        """Differences from DeepSeek's config.json (text_config): the pack and the official config must agree on the geometry."""
        rs = text.get("rope_scaling", {})
        want = {"vocab": text.get("vocab_size"), "dim": text.get("hidden_size"), "n_layers": text.get("num_hidden_layers"),
                "n_heads": text.get("num_attention_heads"), "head_dim": text.get("head_dim"), "rope_dim": text.get("qk_rope_head_dim"),
                "q_lora": text.get("q_lora_rank"), "o_lora": text.get("o_lora_rank"), "o_groups": text.get("o_groups"),
                "n_experts": text.get("n_routed_experts"), "topk": text.get("num_experts_per_tok"),
                "moe_inter": text.get("moe_intermediate_size"), "route_scale": text.get("routed_scaling_factor"),
                "window": text.get("sliding_window"), "index_heads": text.get("index_n_heads"), "index_dim": text.get("index_head_dim"),
                "index_topk": text.get("index_topk"), "cand_source": text.get("candidate_source_layer_id"),
                "cand_blocks": text.get("candidate_topk_blocks"), "cand_block": text.get("candidate_block_size"),
                "rope_theta": text.get("rope_theta"), "compress_rope_theta": text.get("compress_rope_theta"),
                "orig_ctx": rs.get("original_max_position_embeddings"), "rope_factor": rs.get("factor"),
                "beta_fast": rs.get("beta_fast"), "beta_slow": rs.get("beta_slow"), "hc": text.get("hc_mult"),
                "hc_iters": text.get("hc_sinkhorn_iters"), "engram_ngram": text.get("engram_max_ngram_size"),
                "engram_heads": text.get("engram_n_heads"), "engram_dim": text.get("engram_head_dim"),
                "engram_pad_id": text.get("engram_pad_token_id")}
        out = [f"{k}: pack {getattr(self, k)} config.json {v}" for k, v in want.items() if v is not None and getattr(self, k) != v]
        for k, v, f32 in (("eps", text.get("rms_norm_eps"), True), ("hc_eps", text.get("hc_eps"), True)):
            if v is not None and np.float32(getattr(self, k)) != np.float32(v):
                out.append(f"{k}: pack {getattr(self, k)} config.json {v}")
        lists = {"compress_ratios": (self.compress_ratios, text.get("compress_ratios")),
                 "kv_sources": (self.kv_sources, text.get("kv_source_layer_ids")),
                 "index_sources": (self.index_sources, text.get("index_source_layer_ids")),
                 "engram_layers": (self.engram_layers, text.get("engram_layer_ids")),
                 "engram_rows": (self.engram_rows, text.get("engram_num_embeddings"))}
        out += [f"{k}: pack {list(a)} config.json {b}" for k, (a, b) in lists.items() if b is not None and list(a) != list(b)]
        lim = text.get("swiglu_limit")
        if lim is not None and any(x != lim for x in self.swiglu_exp[:self.n_layers] + self.swiglu_shexp[:self.n_layers]):
            out.append(f"swiglu clamps: pack exp {sorted(set(self.swiglu_exp))} shexp {sorted(set(self.swiglu_shexp))}, config.json {lim}")
        return out


# ------------------------------------------------------------------------------------------------ activation roundings (kernel.py)
def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2 x) for positive normal float32 x, exactly (frexp: x = m 2^e, m in [0.5, 1); a power of two has m == 0.5)."""
    m, e = torch.frexp(x)
    e = e - (m == 0.5).to(e.dtype)
    return torch.ldexp(torch.ones_like(x), e)


def fp8_round(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """act_quant(x, 32, "ue8m0", ...): per `block` values along the last dim a power-of-two scale 2^ceil(log2(amax / 448)) (amax >= 1e-4),
    the values rounded to E4M3 (nearest even). Returns the dequantized values (the `inplace` form; model.py:708, 787, and every FP8 GEMM input)."""
    sh = x.shape
    v = x.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = _pow2_ceil(amax / FP8_MAX)
    y = (v / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * s
    return y.reshape(sh)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_E2M1_MID = (_E2M1[1:] + _E2M1[:-1]) / 2


def e2m1_round(v: torch.Tensor) -> torch.Tensor:
    """Round values in [-6, 6] to the E2M1 grid, nearest, ties to the even code (0.25 -> 0, 0.75 -> 1, 2.5 -> 2, 5 -> 4)."""
    a = v.abs()
    i = torch.bucketize(a, _E2M1_MID)                                     # lower code on a tie
    tie = (i < 7) & (a == _E2M1_MID[i.clamp(max=6)]) & (i % 2 == 1)
    i = i + tie.to(i.dtype)
    return torch.copysign(_E2M1[i], v)


def fp4_round(x: torch.Tensor, block: int, e4m3_scale: bool) -> torch.Tensor:
    """fp4_act_quant(x, block, inplace=True): E2M1 values with an E8M0 scale 2^ceil(log2(amax / 6)) per 32 (index q and k, model.py:546, 553)
    or an E4M3 scale (amax / 6 rounded to E4M3) per 16 (the compressed KV, model.py:761)."""
    sh = x.shape
    v = x.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = v.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        s = (amax.clamp_min(FP4_MAX * 2.0 ** -9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        s = _pow2_ceil(amax.clamp_min(FP4_MAX * 2.0 ** -126) / FP4_MAX)
    return (e2m1_round((v / s).clamp(-FP4_MAX, FP4_MAX)) * s).reshape(sh)


# ------------------------------------------------------------------------------------------------ the pieces of model.py
def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm (model.py:281-293): x * rsqrt(mean(x^2) + eps) * w, float32."""
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


_FREQS: dict = {}


def rope_freqs(cfg: DsConfig, compressed: bool) -> torch.Tensor:
    """precompute_freqs_cis's per-pair frequencies (model.py:369-386): plain rope_theta on window-only layers, compress_rope_theta with
    YaRN (original_seq_len, factor, beta_fast / beta_slow) on layers with compress_ratio > 0 (model.py:681-697). float32, rope_dim / 2."""
    key = (cfg.rope_dim, compressed, cfg.rope_theta, cfg.compress_rope_theta, cfg.orig_ctx, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow)
    if key in _FREQS:
        return _FREQS[key]
    dim = cfg.rope_dim
    base, orig = (cfg.compress_rope_theta, cfg.orig_ctx) if compressed else (cfg.rope_theta, 0)
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if orig > 0:
        def corrected_dim(rotations):
            return dim * math.log(orig / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(cfg.beta_fast)), 0)
        high = min(math.ceil(corrected_dim(cfg.beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / cfg.rope_factor * (1 - smooth) + freqs * smooth
    _FREQS[key] = freqs
    return freqs


def rope_table(cfg: DsConfig, compressed: bool, pos: torch.Tensor) -> torch.Tensor:
    """Rows of freqs_cis for the positions `pos` (int64): polar(1, pos * freqs) in complex64, as torch.outer(arange, freqs) gives them."""
    ang = torch.outer(pos.to(torch.int64), rope_freqs(cfg, compressed))
    return torch.polar(torch.ones_like(ang), ang)


def rope_tail(x: torch.Tensor, fc: torch.Tensor, rd: int, inverse: bool = False) -> torch.Tensor:
    """apply_rotary_emb on the last rd values (model.py:392-406): ADJACENT pairs (x[2i], x[2i+1]) as complex numbers times freqs_cis
    (its conjugate with inverse). x [T, d] or [T, h, d], fc [T, rd/2]."""
    tail = x[..., -rd:].float().reshape(*x.shape[:-1], rd // 2, 2).contiguous()
    c = torch.view_as_complex(tail)
    if inverse:
        fc = fc.conj()
    if x.ndim == 3:
        fc = fc[:, None, :]
    r = torch.view_as_real(c * fc).flatten(-2)
    return torch.cat([x[..., :-rd].float(), r], -1)


def hc_split_sinkhorn(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, iters: int, eps: float):
    """kernel.py's hc_split_sinkhorn (as tools/dsv41/ref.py and ds4_kernels.cu hc_split_body): mixes [T, (2 + hc) hc] ->
    pre = sigmoid(m[:hc] s0 + b) + eps, post = 2 sigmoid(m[hc:2hc] s1 + b), comb [T, hc(source), hc(destination)] = row softmax + eps,
    a column normalisation, then iters - 1 rounds of row and column normalisation (each sum + eps)."""
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(-1, hc, hc)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hc_mixes(h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, cfg: DsConfig):
    """Block.hc_mixes (model.py:950-957): h [T, hc, d] flattened, one RMS statistic per token (eps = norm_eps), mixes = (x @ fn.T) * rsqrt."""
    x = h.flatten(1).float()
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.eps)
    return hc_split_sinkhorn((x @ fn.T) * r, scale, base, cfg.hc, cfg.hc_iters, cfg.hc_eps)


def hc_pre(h: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """[T, hc, d] x [T, hc] -> [T, d] (model.py:959-962)."""
    return (mix.unsqueeze(-1) * h).sum(1)


def hc_post(y: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """out[t, k] = post[t, k] y[t] + sum_j comb[t, j, k] res[t, j] (model.py:964-968; an einsum, so no [T, hc, hc, d] temporary)."""
    return post.unsqueeze(-1) * y.unsqueeze(1) + torch.einsum("tjk,tjd->tkd", comb, res)


def window_indices(win: int, seqlen: int, start_pos: int) -> torch.Tensor:
    """get_window_topk_idxs (model.py:409-426): prefill, one row per query over the chunk (-1 before the sequence); decode, the ring oldest first."""
    if start_pos == 0:
        end = torch.arange(seqlen).unsqueeze(1)
        idx = (end - win + 1).clamp(0) + torch.arange(min(seqlen, win))
        return torch.where(idx > end, -1, idx)
    oldest = start_pos % win + 1
    idx = torch.cat([torch.arange(oldest, win), torch.arange(oldest)])
    return torch.where(idx > start_pos, -1, idx).unsqueeze(0)


def sparse_attn(q: torch.Tensor, kv: torch.Tensor, sink: torch.Tensor, idx: torch.Tensor, scale: float, chunk: int = 32) -> torch.Tensor:
    """kernel.py's sparse_attn (as tools/dsv41/ref.py): q [T, H, D], kv [N, D] (K = V), idx [T, K] (-1: none) -> [T, H, D];
    softmax over the selected rows with the per-head sink in the denominator: o = sum_j e^(s_j - m) kv_j / (sum_j e^(s_j - m) + e^(sink - m))."""
    T, H, _ = q.shape
    out = torch.empty_like(q)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        ii = idx[a:b].long()
        valid = ii >= 0
        g = kv[ii.clamp_min(0)]                                           # [t, K, D]
        s = torch.einsum("thd,tkd->thk", q[a:b], g) * scale
        s = s.masked_fill(~valid.unsqueeze(1), float("-inf"))
        m = torch.maximum(s.amax(-1), sink.unsqueeze(0))
        p = torch.exp(s - m.unsqueeze(-1))
        den = p.sum(-1) + torch.exp(sink.unsqueeze(0) - m)
        out[a:b] = torch.einsum("thk,tkd->thd", p, g) / den.unsqueeze(-1)
    return out


def select_candidate_blocks(logits: torch.Tensor, compress_lens, topk_blocks: int, block: int) -> torch.Tensor:
    """Level one of the two-level top-k (model.py:584-611): keep the topk_blocks best blocks (block score = its best position; the block
    holding the query's newest position pinned in); a bool mask shaped like logits."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block), value=float("-inf"))
    scores = scores.unflatten(-1, (-1, block)).amax(dim=-1)
    nb = scores.size(-1)
    last = (compress_lens - 1) // block
    scores = scores.masked_fill(torch.arange(nb) == last, float("inf"))
    top = scores.topk(min(topk_blocks, nb), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block, dim=-1)[..., :width]


def route(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, cfg: DsConfig):
    """Gate.forward (model.py:811-829): scores = sqrt(softplus(x @ W.T)) in float32; the experts are the top-k of scores + bias (float32);
    the weights are the UNBIASED scores of those experts, / (sum + 1e-20), x route_scale. Returns (weights [T, k], indices [T, k])."""
    scores = F.softplus(x.float() @ w.float().T).sqrt()
    idx = (scores + bias.float()).topk(cfg.topk, dim=-1)[1]
    wts = scores.gather(1, idx)
    if cfg.norm_topk and cfg.topk > 1:
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)
    return wts * cfg.route_scale, idx


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Expert.forward's middle (model.py:845-850): up clamped to [-limit, limit], gate only from above, silu(gate) * up (limit <= 0: no clamp)."""
    gate, up = gate.float(), up.float()
    if limit > 0:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    return F.silu(gate) * up


def engram_gate(h: torch.Tensor, key: torch.Tensor, value: torch.Tensor, qk: torch.Tensor, eps: float, clamp: float = 1e-6) -> torch.Tensor:
    """Engram.forward after wkv (model.py:355-365): h [T, hc, d], key [T, hc, d], value [T, d], qk = q_weight * k_weight [hc, d].
    gate = sigmoid(signed sqrt of the normalised dot), per token and hc copy; out = h + gate value."""
    d = h.shape[-1]
    h = h.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * qk * key).sum(-1) * rstd * d ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp).sqrt(), dot))
    return h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)


class EngramHasher:
    """engram.py's NgramHashState (after tools/dsv41/engram_hash.py; engram.py is not in the download). Position p hashes the n-grams
    (2 .. max_ngram) that end there: tokens go through the compressed token map, slots before the sequence start take map[pad_id];
    rolling XOR of token * multiplier[slot], each n-gram size / head modulo its prime, plus the column's row offset in the layer's table.
    multipliers [L, max_ngram], primes / offsets [L, (max_ngram - 1) * heads] (column = (n - 2) * heads + head), all int64."""

    def __init__(self, token_map: np.ndarray, multipliers: np.ndarray, primes: np.ndarray, offsets: np.ndarray, max_ngram: int,
                 heads: int, pad_id: int):
        self.tm = np.asarray(token_map, dtype=np.int64)
        self.mult = np.asarray(multipliers, dtype=np.int64)
        self.primes = np.asarray(primes, dtype=np.int64)
        self.off = np.asarray(offsets, dtype=np.int64)
        self.ngram, self.heads = max_ngram, heads
        self.pad = int(self.tm[pad_id])

    def ids(self, history: list[int], start: int, n: int) -> np.ndarray:
        """Absolute table rows [n, L, cols] for positions start .. start + n - 1 of `history` (the whole sequence so far)."""
        c = self.tm[np.asarray(history[:start + n], dtype=np.int64)]
        pos = np.arange(start, start + n)
        toks = np.stack([np.where(pos - s >= 0, c[np.clip(pos - s, 0, None)], self.pad) for s in range(self.ngram)], axis=-1)
        prod = toks[:, None, :] * self.mult[None]                           # [n, L, max_ngram]
        rolling, out = prod[..., 0], []
        for k in range(1, self.ngram):
            rolling = np.bitwise_xor(rolling, prod[..., k])
            out.append(rolling[..., None] % self.primes[None, :, (k - 1) * self.heads:k * self.heads])
        return np.concatenate(out, axis=-1) + self.off[None]


# ------------------------------------------------------------------------------------------------ the pack
_KV_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_KV_NP = {0: "<u1", 1: "<i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "<u1", 10: "<u8", 11: "<i8", 12: "<f8"}


def gguf_kv(path: str, max_strings: int = 4096) -> dict:
    """A GGUF file's metadata with array values (gguf_header.read_header keeps only their lengths). String arrays longer than
    max_strings (the vocabulary, the merges) are skipped: {"array_of": 8, "length": n}."""
    with open(path, "rb", buffering=1 << 20) as f:
        def take(n):
            b = f.read(n)
            if len(b) != n:
                raise gh.GGUFError(f"{path}: header ends early")
            return b

        def u(fmt):
            return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

        def s():
            return take(u("<Q")).decode("utf-8", errors="replace")

        def val(t):
            if t in _KV_FMT:
                return u(_KV_FMT[t])
            if t == 8:
                return s()
            if t == 9:
                et, n = u("<I"), u("<Q")
                if et in _KV_NP:
                    a = np.frombuffer(take(n * np.dtype(_KV_NP[et]).itemsize), dtype=_KV_NP[et])
                    return a.tolist() if n <= 65536 else a
                if et == 8 and n > max_strings:
                    for _ in range(n):
                        f.seek(u("<Q"), 1)
                    return {"array_of": 8, "length": n}
                return [val(et) for _ in range(n)]
            raise gh.GGUFError(f"{path}: metadata type {t}")
        if take(4) != b"GGUF":
            raise gh.GGUFError(f"{path}: not a GGUF file")
        _version, _nt, nkv = u("<I"), u("<Q"), u("<Q")
        kv = {}
        for _ in range(nkv):
            k = s()
            kv[k] = val(u("<I"))
    return kv


class MissingTensor(KeyError):
    pass


class GgufPack:
    """The pack's model shards and its Engram file: tensor name -> (file, header, tensor info). Only complete files are read (a download
    in progress is `<name>.part` and is never opened for data); shard 1's metadata is read from its header, which a .part already has."""

    def __init__(self, pack_dir: Path, engram: Path | None = None):
        self.dir = Path(pack_dir)
        self.where: dict[str, tuple[str, dict, dict]] = {}
        self.kv: dict | None = None
        self.split_count, self.shards, self.engram_file = None, {}, None
        files = sorted(self.dir.glob("*.gguf"))
        engram_resolved = Path(engram).resolve() if engram is not None else None
        if engram_resolved is not None and not any(f.resolve() == engram_resolved for f in files):
            files.append(Path(engram))
        counts = set()
        for p in files:
            low = p.name.lower()
            is_explicit_engram = engram_resolved is not None and p.resolve() == engram_resolved
            if not is_explicit_engram and ("dspark" in low or "mmproj" in low):
                continue
            h = gh.read_header(str(p))
            arch = str(h["kv"].get("general.architecture", ""))
            no = int(h["kv"].get("split.no", 0))
            tnames = [t["name"] for t in h["tensors"]]
            has_engram_table = any(n == "per_layer_token_embd.weight" or n.endswith(".engram_embd.weight") for n in tnames)
            only_engram_tables = bool(tnames) and all(
                n == "per_layer_token_embd.weight" or n.endswith(".engram_embd.weight") for n in tnames
            )
            is_engram = (
                is_explicit_engram
                or arch.endswith("-engram")
                or arch == "engram"
                or ("engram" in low and (not arch or arch == ARCH))
                or (not arch and only_engram_tables)
            )
            if is_engram:
                self.engram_file = p.name
            elif arch == ARCH or (not arch and no > 0 and "split.count" in h["kv"]):
                # gguf-split writes the model's metadata into shard 1 only: shards 2.. carry just split.no / split.count / split.tensors.count
                counts.add(int(h["kv"].get("split.count", 1)))
                if no + 1 in self.shards:
                    raise ValueError(f"{self.dir}: two files claim shard {no + 1}: {self.shards[no + 1]} and {p.name}")
                self.shards[no + 1] = p.name
                if no == 0:
                    self.kv = gguf_kv(str(p))
                if has_engram_table and self.engram_file is None:
                    self.engram_file = p.name
            else:
                continue
            for t in h["tensors"]:
                self.where[t["name"]] = (str(p), h, t)
        if self.kv is None:                                                   # shard 1 still downloading: its header is complete
            part = sorted(self.dir.glob("*-00001-of-*.gguf.part"))
            if not part:
                raise FileNotFoundError(f"{self.dir}: no shard 1 of a {ARCH} GGUF (complete or .part)")
            self.kv = gguf_kv(str(part[0]))
        self.split_count = int(self.kv.get("split.count", 1))
        if counts - {self.split_count}:
            raise ValueError(f"{self.dir}: shards of different splits (split.count {sorted(counts | {self.split_count})})")
        tok = self.kv.get("tokenizer.ggml.tokens")
        self.vocab = int(tok["length"] if isinstance(tok, dict) else len(tok))
        self._fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()

    def missing(self) -> str:
        miss = [i for i in range(1, (self.split_count or 1) + 1) if i not in self.shards]
        parts = [f"shards not present: {miss}" if miss else "all model shards present",
                 "Engram file present" if self.engram_file else "Engram file not present"]
        return "; ".join(parts)

    def has(self, name: str) -> bool:
        return name in self.where

    def info(self, name: str):
        if name not in self.where:
            raise MissingTensor(f"{name}: not in the files present ({self.missing()})")
        return self.where[name]

    def shape(self, name: str) -> list[int]:
        return list(reversed(self.info(name)[2]["ne"]))

    def read(self, name: str) -> torch.Tensor:
        """The whole tensor as float32, torch order (reversed ne: a matrix is [out, in])."""
        path, h, t = self.info(name)
        n = int(np.prod(t["ne"]))
        if t["type_name"] in ("I32", "I64"):
            return torch.from_numpy(self.read_ints(name))
        a = dequant.read_range(path, h, t, 0, n)
        return torch.from_numpy(a).reshape(list(reversed(t["ne"])))

    def read_slab(self, name: str, index: int) -> torch.Tensor:
        """Slab `index` along the slowest dimension (one expert of a [in, out, n_experts] tensor) as float32 [out, in]."""
        path, h, t = self.info(name)
        n = int(np.prod(t["ne"][:-1]))
        a = dequant.read_range(path, h, t, index * n, n)
        return torch.from_numpy(a).reshape(list(reversed(t["ne"][:-1])))

    def read_ints(self, name: str) -> np.ndarray:
        path, h, t = self.info(name)
        dt = {"I32": "<i4", "I64": "<i8"}[t["type_name"]]
        with open(path, "rb") as f:
            f.seek(h["data_offset"] + t["offset"])
            a = np.frombuffer(f.read(t["nbytes"]), dtype=dt)
        return a.astype(np.int64).reshape(list(reversed(t["ne"])))

    def _fd(self, path: str) -> int:
        with self._fd_lock:
            if path not in self._fds:
                self._fds[path] = os.open(path, os.O_RDONLY)
            return self._fds[path]

    def read_rows(self, name: str, rows) -> torch.Tensor:
        """Rows of a 2-D tensor (token_embd, an Engram table) as float32 [len(rows), ne0], each read with its own pread."""
        path, h, t = self.info(name)
        _tn, blck, tsize = gh.TYPES[t["type"]]
        ne0 = t["ne"][0]
        rb = ne0 // blck * tsize
        base = h["data_offset"] + t["offset"]
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if rows.size and (rows.min() < 0 or rows.max() >= t["ne"][1]):
            raise IndexError(f"{name}: row out of range [0, {t['ne'][1]})")
        fd = self._fd(path)
        order = np.argsort(rows, kind="stable")
        buf = bytearray(rb * rows.size)
        for k in order:
            buf[k * rb:(k + 1) * rb] = os.pread(fd, rb, base + int(rows[k]) * rb)
        return torch.from_numpy(dequant.dequantize(t["type_name"], bytes(buf), rows.size * ne0)).reshape(rows.size, ne0)

    def has_engram_tables(self) -> bool:
        """True if the Engram hash tables are present either as 1017 tensors or as 1214 `--ple` KV metadata."""
        if all(self.has(n) for n in ("engram_token_map.weight", "engram_multipliers.weight", "engram_primes.weight", "engram_offsets.weight")):
            return True
        kv = self.kv or {}
        has_tm = self.has("engram_token_map.weight") or f"{ARCH}.engram.token_map" in kv
        has_m = self.has("engram_multipliers.weight") or f"{ARCH}.ple.layer_multipliers" in kv or f"{ARCH}.engram.multipliers" in kv
        has_p = self.has("engram_primes.weight") or f"{ARCH}.ple.head_vocab_sizes" in kv or f"{ARCH}.engram.primes" in kv
        has_o = self.has("engram_offsets.weight") or f"{ARCH}.ple.head_offsets" in kv or f"{ARCH}.engram.offsets" in kv
        return has_tm and has_m and has_p and has_o

    def engram_tables(self, cfg: DsConfig) -> dict[str, np.ndarray]:
        """The 4 Engram hash tables as int64 arrays (TTQ/1017 per-layer 0-based layout), from GGUF tensors or KV metadata."""
        L, ngram, cols = len(cfg.engram_layers), cfg.engram_ngram, cfg.engram_cols
        kv = self.kv or {}

        def _kv(*keys):
            for k in keys:
                key = f"{ARCH}.{k}"
                if key in kv:
                    return key, kv[key]
            raise MissingTensor(f"neither tensor nor KV metadata ({' / '.join(f'{ARCH}.{k}' for k in keys)}) present ({self.missing()})")

        if self.has("engram_token_map.weight"):
            tm = self.read_ints("engram_token_map.weight")
        else:
            _, v = _kv("engram.token_map")
            tm = np.asarray(v, dtype=np.int64).reshape(-1)

        if self.has("engram_multipliers.weight"):
            mult = self.read_ints("engram_multipliers.weight")
        else:
            k, v = _kv("ple.layer_multipliers", "engram.multipliers")
            a = np.asarray(v, dtype=np.int64)
            if a.size != L * ngram:
                raise ValueError(f"{k}: length {a.size}, expected {L} x {ngram}")
            mult = a.reshape(L, ngram)

        if self.has("engram_primes.weight"):
            primes = self.read_ints("engram_primes.weight")
        else:
            k, v = _kv("ple.head_vocab_sizes", "engram.primes")
            a = np.asarray(v, dtype=np.int64)
            if a.size != L * cols:
                raise ValueError(f"{k}: length {a.size}, expected {L} x {cols}")
            primes = a.reshape(L, cols)

        if self.has("engram_offsets.weight"):
            offs = self.read_ints("engram_offsets.weight")
        else:
            k, v = _kv("ple.head_offsets", "engram.offsets")
            a = np.asarray(v, dtype=np.int64)
            if a.size != L * cols:
                raise ValueError(f"{k}: length {a.size}, expected {L} x {cols}")
            offs = a.reshape(L, cols)
            if k == f"{ARCH}.ple.head_offsets" and L > 0 and cols > 0:
                offs = offs - offs[:, :1]

        return {
            "engram_token_map.weight": tm,
            "engram_multipliers.weight": mult,
            "engram_primes.weight": primes,
            "engram_offsets.weight": offs,
        }

    def engram_layer_offset(self, cfg: DsConfig, k: int) -> int:
        """Row offset of Engram layer index `k` inside combined `per_layer_token_embd.weight`."""
        key = f"{ARCH}.ple.head_offsets"
        if self.kv and key in self.kv and cfg.engram_cols > 0:
            offs = self.kv[key]
            if len(offs) == len(cfg.engram_layers) * cfg.engram_cols:
                return int(offs[k * cfg.engram_cols])
        return int(sum(cfg.engram_rows[:k]))

    def read_engram_rows(self, cfg: DsConfig, li: int, rows) -> torch.Tensor:
        """Rows of Engram layer `li` from `blk.{li}.engram_embd.weight` or combined `per_layer_token_embd.weight`."""
        name = f"blk.{li}.engram_embd.weight"
        if self.has(name):
            return self.read_rows(name, rows)
        k = cfg.engram_layers.index(li)
        n_rows = cfg.engram_rows[k]
        arr = np.asarray(rows, dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() >= n_rows):
            raise IndexError(f"per_layer_token_embd.weight (layer {li}): row out of range [0, {n_rows})")
        return self.read_rows("per_layer_token_embd.weight", arr + self.engram_layer_offset(cfg, k))


# per layer: key -> GGUF name under blk.N. (model.py parameter in the comment); shapes are checked against expected_shapes
LAYER_TENSORS = {
    "attn_norm": "attn_norm.weight",                  # attn_norm.weight
    "wq_a": "attn_q_a.weight",                        # attn.wq_a      [q_lora, dim]
    "q_norm": "attn_q_a_norm.weight",                 # attn.q_norm
    "wq_b": "attn_q_b.weight",                        # attn.wq_b      [heads * head_dim, q_lora]
    "wkv": "attn_kv.weight",                          # attn.wkv       [head_dim, dim]
    "kv_norm": "attn_kv_a_norm.weight",               # attn.kv_norm
    "sink": "attn_sinks.weight",                      # attn.attn_sink [heads]
    "wo_a": "attn_output_a.weight",                   # attn.wo_a      [groups, o_lora, heads * head_dim / groups] (GGUF 3-D)
    "wo_b": "attn_output_b.weight",                   # attn.wo_b      [dim, groups * o_lora]
    "cmp_wkv": "attn_compressor_kv.weight",           # attn.compressor.wkv   [head_dim, dim]  (kv sources)
    "cmp_wgate": "attn_compressor_gate.weight",       # attn.compressor.wgate [head_dim, dim]  (kv sources with ratio > 1)
    "cmp_norm": "attn_compressor_norm.weight",        # attn.compressor.norm
    "ix_wq_b": "indexer.attn_q_b.weight",             # attn.indexer.wq_b [index_heads * index_dim, q_lora] (index sources)
    "ix_proj": "indexer.proj.weight",                 # attn.indexer.weights_proj [index_heads, dim]
    "ix_wk": "indexer.attn_k.weight",                 # attn.indexer.wk [index_dim, head_dim] (index sources that are kv sources)
    "ix_k_norm": "indexer.k_norm.weight",             # attn.indexer.k_norm
    "hc_attn_fn": "hc_attn_fn.weight",                # hc_attn_fn [(2 + hc) hc, hc * dim]
    "hc_attn_base": "hc_attn_base.weight",
    "hc_attn_scale": "hc_attn_scale.weight",
    "hc_ffn_fn": "hc_ffn_fn.weight",
    "hc_ffn_base": "hc_ffn_base.weight",
    "hc_ffn_scale": "hc_ffn_scale.weight",
    "ffn_norm": "ffn_norm.weight",
    "gate_w": "ffn_gate_inp.weight",                  # ffn.gate.weight [n_experts, dim]
    "gate_b": "exp_probs_b.bias",                     # ffn.gate.bias   [n_experts]
    "sh_w1": "ffn_gate_shexp.weight",                 # ffn.shared_experts.w1 [inter, dim]
    "sh_w3": "ffn_up_shexp.weight",                   # ffn.shared_experts.w3 [inter, dim]
    "sh_w2": "ffn_down_shexp.weight",                 # ffn.shared_experts.w2 [dim, inter]
    "eg_wkv": "engram_wkv.weight",                    # engram.wkv [(hc + 1) dim, cols * engram_dim] (engram layers)
    "eg_q": "engram_q.weight",                        # engram.q_weight [hc, dim]
    "eg_k": "engram_k.weight",                        # engram.k_weight [hc, dim]
}
LAYER_TENSOR_ALIASES = {
    "eg_wkv": ("engram_wkv.weight", "engram_kv.weight"),
}
EXPERT_TENSORS = {"w1": "ffn_gate_exps.weight", "w3": "ffn_up_exps.weight", "w2": "ffn_down_exps.weight"}   # [in, out, n_experts]
GLOBAL_TENSORS = {"embed": "token_embd.weight", "head": "output.weight", "out_norm": "output_norm.weight"}


def layer_tensor_name(pack: GgufPack, li: int, key: str) -> str:
    """GGUF tensor name for layer `li` and logical `key` (supports both 1017 and 1214 `--ple` names)."""
    cands = LAYER_TENSOR_ALIASES.get(key, (LAYER_TENSORS[key],))
    for part in cands:
        name = f"blk.{li}.{part}"
        if pack.has(name):
            return name
    return f"blk.{li}.{cands[0]}"


def layer_keys(cfg: DsConfig, li: int) -> list[str]:
    ratio = cfg.compress_ratios[li]
    keys = [k for k in LAYER_TENSORS if not k.startswith(("cmp_", "ix_", "eg_"))]
    if ratio and li in cfg.kv_sources:
        keys += ["cmp_wkv", "cmp_norm"] + (["cmp_wgate"] if ratio > 1 else [])
    if ratio and li in cfg.index_sources:
        keys += ["ix_wq_b", "ix_proj"] + (["ix_wk", "ix_k_norm"] if li in cfg.kv_sources else [])
    if li in cfg.engram_layers:
        keys += ["eg_wkv", "eg_q", "eg_k"]
    return keys


def expected_shapes(cfg: DsConfig) -> dict:
    d, H, D, hc = cfg.dim, cfg.n_heads, cfg.head_dim, cfg.hc
    mix = (2 + hc) * hc
    return {"attn_norm": [d], "wq_a": [cfg.q_lora, d], "q_norm": [cfg.q_lora], "wq_b": [H * D, cfg.q_lora], "wkv": [D, d],
            "kv_norm": [D], "sink": [H], "wo_a": [cfg.o_groups, cfg.o_lora, H * D // cfg.o_groups], "wo_b": [d, cfg.o_groups * cfg.o_lora],
            "cmp_wkv": [D, d], "cmp_wgate": [D, d], "cmp_norm": [D], "ix_wq_b": [cfg.index_heads * cfg.index_dim, cfg.q_lora],
            "ix_proj": [cfg.index_heads, d], "ix_wk": [cfg.index_dim, D], "ix_k_norm": [cfg.index_dim],
            "hc_attn_fn": [mix, hc * d], "hc_attn_base": [mix], "hc_attn_scale": [3], "hc_ffn_fn": [mix, hc * d], "hc_ffn_base": [mix],
            "hc_ffn_scale": [3], "ffn_norm": [d], "gate_w": [cfg.n_experts, d], "gate_b": [cfg.n_experts], "sh_w1": [cfg.moe_inter, d],
            "sh_w3": [cfg.moe_inter, d], "sh_w2": [d, cfg.moe_inter], "eg_wkv": [(hc + 1) * d, cfg.engram_cols * cfg.engram_dim],
            "eg_q": [hc, d], "eg_k": [hc, d], "eg_qk": [hc, d], "w1": [cfg.moe_inter, d], "w3": [cfg.moe_inter, d], "w2": [d, cfg.moe_inter]}


class PackWeights:
    """The weights the model asks for, from a GgufPack: dense layers dequantized once and kept, routed experts through an LRU cache,
    Engram rows and embedding rows on demand. Dequantization runs in a thread pool (the ggml C code releases the GIL)."""

    def __init__(self, pack: GgufPack, cfg: DsConfig, expert_cache_bytes: int, threads: int, log=None, experts: str = "pack",
                 weights: str = "pack", resident=None):
        """experts: 'pack' or 'bfp4' (every routed expert BFP4-rounded). weights: 'pack', or 'device': non-expert tensors as
        device_form() says, and the routed experts of `resident` ({(layer, expert)}, from tt/tools/ds41_plan.py) BFP4-rounded while every
        other expert keeps the pack's values (the host CPU lane computes those from the pack's codes)."""
        if experts not in EXPERT_FORMS:
            raise ValueError(f"experts: {experts!r} is not one of {EXPERT_FORMS}")
        if weights not in WEIGHT_FORMS:
            raise ValueError(f"weights: {weights!r} is not one of {WEIGHT_FORMS}")
        if weights == "device" and (resident is None or experts != "pack"):
            raise ValueError("weights 'device' needs a resident set and experts 'pack' (the plan decides which experts are BFP4)")
        self.pack, self.cfg, self.expert_form, self.weight_form = pack, cfg, experts, weights
        self.resident = None if resident is None else {(int(li), int(e)) for li, e in resident}
        self._round = self._round8 = None
        if experts == "bfp4" or weights == "device":
            sys.path.insert(0, str(HERE))
            import bfp_round  # noqa: E402  (tt/ref/bfp_round.py: tt-lab's packer, requant.cpp:36-83, in C)
            bfp_round.lib()                                                     # build before the pool threads need it
            self._round = lambda a: bfp_round.round_bfp_(a, 3)
            if weights == "device":
                self._round8 = lambda a: bfp_round.round_bfp_(a, 7)
        self.pool = ThreadPoolExecutor(max(1, threads))
        self.cap = int(expert_cache_bytes)
        self._layers: dict[int, dict] = {}
        self._experts: collections.OrderedDict = collections.OrderedDict()
        self._expert_bytes = 0
        self._head = None
        self._out_norm = None
        self._hasher = None
        self.shapes = expected_shapes(cfg)
        self.stats = {"expert_loads": 0, "expert_hits": 0, "expert_load_s": 0.0, "dense_load_s": 0.0, "dense_bfp8": 0, "experts_bfp4": 0}
        self.log = log or (lambda m: None)

    def _device(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """A non-expert tensor as the device holds it (weights 'device'), else unchanged."""
        if self._round8 is None:
            return t
        if device_form(self.pack.info(name)[2]["type_name"], t.shape) == "keep":
            return t
        self.stats["dense_bfp8"] += 1
        return torch.from_numpy(self._round8(np.ascontiguousarray(t.numpy(), dtype=np.float32)))

    def _expert_rounded(self, li: int, e: int) -> bool:
        if self.weight_form == "device":
            return (li, e) in self.resident
        return self._round is not None

    def _check(self, key: str, t: torch.Tensor, li: int):
        want = self.shapes[key]
        if list(t.shape) != want:
            raise ValueError(f"layer {li} {key}: shape {list(t.shape)}, expected {want}")

    def layer(self, li: int) -> dict:
        if li not in self._layers:
            t0 = time.monotonic()
            keys = layer_keys(self.cfg, li)
            if li in self.cfg.engram_layers and self.pack.has(f"blk.{li}.engram_gate.weight"):
                keys = [k for k in keys if k not in ("eg_q", "eg_k")] + ["eg_qk"]
            names = [f"blk.{li}.engram_gate.weight" if k == "eg_qk" else layer_tensor_name(self.pack, li, k) for k in keys]
            for n in names:
                self.pack.info(n)                                              # a missing shard fails here, before any work

            def _load(k_n):
                k, n = k_n
                t = self.pack.read(n)
                return t if k == "eg_qk" else self._device(n, t)

            got = list(self.pool.map(_load, zip(keys, names)))
            W = {}
            for k, t in zip(keys, got):
                if k == "wo_a" and t.ndim == 2 and list(t.shape) == [
                    self.cfg.o_groups * self.cfg.o_lora, self.cfg.n_heads * self.cfg.head_dim // self.cfg.o_groups
                ]:
                    t = t.reshape(self.cfg.o_groups, self.cfg.o_lora, -1)
                self._check(k, t, li)
                W[k] = t.contiguous()
            if "eg_q" in W:
                W["eg_qk"] = W["eg_q"] * W["eg_k"]                             # model.py:356: only ever used as a product
            self._layers[li] = W
            dt = time.monotonic() - t0
            self.stats["dense_load_s"] += dt
            self.log(f"layer {li}: {len(W)} dense tensors, {sum(t.numel() for t in W.values()) * 4 / 1e9:.2f} GB float32 in {dt:.1f} s")
        return self._layers[li]

    EXPERT_CHUNKS = 4                                                        # row chunks per expert tensor (one decode step loads ~6)

    def _load_experts(self, li: int, need: list) -> dict:
        """{e: (w1, w2, w3)} for experts `need` of layer li. Each tensor is dequantized in EXPERT_CHUNKS row ranges on the pool, so the
        handful of experts a decode step misses keeps every thread busy (one task per expert left most of them idle: 12 s a token)."""
        out, jobs = {}, []
        for e in need:
            out[e] = {}
            rnd = self._expert_rounded(li, e)
            self.stats["experts_bfp4"] += int(rnd)
            for role, base in EXPERT_TENSORS.items():
                path, h, t = self.pack.info(f"blk.{li}.{base}")
                cols, rows = int(t["ne"][0]), int(t["ne"][1])                   # ne = [in, out, n_experts]: expert e is [out, in]
                dst = np.empty((rows, cols), np.float32)                        # numpy: pool threads are outside torch's inference mode
                out[e][role] = dst
                step = -(-rows // self.EXPERT_CHUNKS)
                for r0 in range(0, rows, step):
                    jobs.append((path, h, t, (e * rows + r0) * cols, min(step, rows - r0), dst, r0, rnd))

        def run(j):
            path, h, t, start, nrows, dst, r0, rnd = j
            a = dequant.read_range(path, h, t, start, nrows * dst.shape[1]).reshape(nrows, dst.shape[1])
            dst[r0:r0 + nrows] = self._round(np.ascontiguousarray(a, dtype=np.float32)) if rnd else a
        for _ in self.pool.map(run, jobs):
            pass
        for e in need:
            for role in out[e]:
                out[e][role] = torch.from_numpy(out[e][role])
                self._check(role, out[e][role], li)
        return {e: (out[e]["w1"], out[e]["w2"], out[e]["w3"]) for e in need}

    def experts(self, li: int, ids) -> dict:
        """{e: (w1, w2, w3)} float32 for the experts `ids` of layer li (loaded in parallel, then cached)."""
        res, need = {}, []
        for e in ids:
            key = (li, int(e))
            if key in self._experts:
                self._experts.move_to_end(key)
                res[int(e)] = self._experts[key]
                self.stats["expert_hits"] += 1
            else:
                need.append(int(e))
        if need:
            t0 = time.monotonic()
            for e, w in self._load_experts(li, need).items():
                res[e] = w
                nb = sum(t.numel() * 4 for t in w)
                self._experts[(li, e)] = w
                self._expert_bytes += nb
            self.stats["expert_loads"] += len(need)
            self.stats["expert_load_s"] += time.monotonic() - t0
            keep = {(li, int(e)) for e in ids}
            while self._expert_bytes > self.cap and self._experts:
                key = next(iter(self._experts))
                if key in keep:                                                 # never evict what this call returns
                    break
                w = self._experts.pop(key)
                self._expert_bytes -= sum(t.numel() * 4 for t in w)
        return res

    def embed_rows(self, ids) -> torch.Tensor:
        return self.pack.read_rows(GLOBAL_TENSORS["embed"], ids)

    def head(self) -> torch.Tensor:
        if self._head is None:
            t0 = time.monotonic()
            self._head = self._device(GLOBAL_TENSORS["head"], self.pack.read(GLOBAL_TENSORS["head"])).contiguous()
            if list(self._head.shape) != [self.cfg.vocab, self.cfg.dim]:
                raise ValueError(f"output.weight: shape {list(self._head.shape)}")
            self.log(f"head: {self._head.numel() * 4 / 1e9:.2f} GB float32 in {time.monotonic() - t0:.1f} s")
        return self._head

    def out_norm(self) -> torch.Tensor:
        if self._out_norm is None:
            self._out_norm = self.pack.read(GLOBAL_TENSORS["out_norm"])
        return self._out_norm

    def engram_rows(self, li: int, rows: np.ndarray) -> torch.Tensor:
        return self.pack.read_engram_rows(self.cfg, li, rows)

    def engram_hasher(self) -> EngramHasher:
        if self._hasher is None:
            c = self.cfg
            tabs = self.pack.engram_tables(c)
            self._hasher = EngramHasher(tabs["engram_token_map.weight"], tabs["engram_multipliers.weight"],
                                        tabs["engram_primes.weight"], tabs["engram_offsets.weight"],
                                        c.engram_ngram, c.engram_heads, c.engram_pad_id)
            check_engram_params(self._hasher, c)
        return self._hasher


def check_engram_params(hs: EngramHasher, cfg: DsConfig):
    """The pack's hash tables against the geometry: per layer the primes sum to the table rows and the offsets are their running sum."""
    L = len(cfg.engram_layers)
    if hs.mult.shape != (L, cfg.engram_ngram) or hs.primes.shape != (L, cfg.engram_cols) or hs.off.shape != (L, cfg.engram_cols):
        raise ValueError(f"engram tables: multipliers {hs.mult.shape}, primes {hs.primes.shape}, offsets {hs.off.shape}")
    for i in range(L):
        if int(hs.primes[i].sum()) != cfg.engram_rows[i]:
            raise ValueError(f"engram layer {cfg.engram_layers[i]}: primes sum to {int(hs.primes[i].sum())}, table has {cfg.engram_rows[i]}")
        if not np.array_equal(hs.off[i], np.concatenate([[0], np.cumsum(hs.primes[i])[:-1]])):
            raise ValueError(f"engram layer {cfg.engram_layers[i]}: offsets are not the running sum of the primes")


# ------------------------------------------------------------------------------------------------ the model
class Rows:
    """A growing [n, width] float32 buffer (model.py's preallocated caches, grown by doubling)."""

    def __init__(self, width: int):
        self.buf = torch.zeros(0, width)
        self.n = 0

    def put(self, start: int, rows: torch.Tensor):
        end = start + rows.shape[0]
        if end > self.buf.shape[0]:
            new = torch.zeros(max(end, 2 * self.buf.shape[0], 16), self.buf.shape[1])
            new[:self.n] = self.buf[:self.n]
            self.buf = new
        self.buf[start:end] = rows
        self.n = max(self.n, end)

    def view(self, n: int) -> torch.Tensor:
        if n > self.n:
            raise IndexError(f"cache has {self.n} rows, {n} asked")
        return self.buf[:n]


class SeqState:
    """One sequence's caches: the window rings, the compressors' partial groups, the compressed KV and the index keys, the tokens."""

    def __init__(self, cfg: DsConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        c = self.cfg
        self.pos = 0
        self.tokens: list[int] = []
        self.window: dict[int, torch.Tensor] = {}
        self.cmp_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.cmp_kv: dict[int, Rows] = {li: Rows(c.head_dim) for li in c.kv_sources}
        self.index_k: dict[int, Rows] = {li: Rows(c.index_dim) for li in c.kv_sources if li in c.index_sources}


class Runtime:
    """model.py's SharedAttentionRuntime for one sequence in one forward: what sources hand to the layers after them."""

    def __init__(self):
        self.cmp_src: int | None = None
        self.index_src: int | None = None
        self.topk: torch.Tensor | None = None
        self.cand: torch.Tensor | None = None


class DsModel:
    """DeepSeek-V4.1's text forward (model.py Transformer.forward, :1244-1275), float32, batch = independent sequences.

    Per-token ops (hyper-connections, norms, Engram, MoE) run over all sequences' tokens at once; attention runs per sequence on its state.
    `weights` provides layer(li), experts(li, ids), embed_rows(ids), head(), out_norm(), engram_rows(li, rows), engram_hasher()."""

    def __init__(self, cfg: DsConfig, weights, act_quant: str = "model", n_layers: int | None = None, log=None):
        if act_quant not in ACT_QUANT_MODES:
            raise ValueError(f"act_quant: one of {ACT_QUANT_MODES}")
        self.cfg, self.w = cfg, weights
        self.aq_gemm = act_quant == "model"
        self.aq_explicit = act_quant in ("model", "explicit")
        self.act_quant = act_quant
        self.n_layers = cfg.n_layers if n_layers is None else min(n_layers, cfg.n_layers)
        self.log = log or (lambda m: None)
        self.last_route: tuple | None = None
        self.expert_batch = 32

    # activation roundings
    def g8(self, x):
        """The FP8 input of a GEMM whose model.py weight is FP8 or FP4 (linear(), model.py:186-205)."""
        return fp8_round(x) if self.aq_gemm else x.float()

    def e8(self, x):
        return fp8_round(x) if self.aq_explicit else x

    def e4(self, x, block, e4m3):
        return fp4_round(x, block, e4m3) if self.aq_explicit else x

    def new_state(self) -> SeqState:
        return SeqState(self.cfg)

    @torch.inference_mode()
    def forward(self, batch: list, after_layer=None) -> tuple[torch.Tensor, list]:
        """batch: [(ids, start_pos, SeqState)]: start_pos 0 = prefill (any length, the state is reset), start_pos > 0 = one token at
        start_pos == state.pos. Returns (the final normed hidden states [sum T, dim], the [a, b) rows of each sequence).
        after_layer(li, h [sum T, hc, dim], segs) runs after each block."""
        cfg = self.cfg
        segs, ids_all, hashes = [], [], []
        for ids, start, st in batch:
            ids = [int(i) for i in ids]
            if start == 0:
                st.reset()
            elif len(ids) != 1 or start != st.pos:
                raise ValueError(f"decode takes one token at the state's position {st.pos}, got {len(ids)} at {start} (model.py)")
            st.tokens.extend(ids)
            segs.append((len(ids_all), len(ids_all) + len(ids)))
            ids_all += ids
            if cfg.engram_layers and any(li < self.n_layers for li in cfg.engram_layers):
                hashes.append(self.w.engram_hasher().ids(st.tokens, start, len(ids)))
        hash_all = np.concatenate(hashes, 0) if hashes else None
        h = self.w.embed_rows(ids_all).float()
        h = h.unsqueeze(1).repeat(1, cfg.hc, 1)                                 # model.py:1261
        pre = torch.zeros(h.shape[0], cfg.hc)
        pre[:, 0] = 1.0                                                         # make_identity_pre_mix
        rts = [Runtime() for _ in batch]
        if after_layer is not None:
            after_layer(-1, h, segs)
        for li in range(self.n_layers):
            t0 = time.monotonic()
            W = self.w.layer(li)
            if li in cfg.engram_layers:
                h = self.engram(li, W, h, hash_all[:, cfg.engram_layers.index(li)])
            h, pre = self.block(li, W, h, pre, batch, segs, rts)
            if after_layer is not None:
                after_layer(li, h, segs)
            self.log(f"layer {li}: {time.monotonic() - t0:.1f} s ({h.shape[0]} tokens)")
        for ids, start, st in batch:
            st.pos = start + len(ids)
        x = hc_pre(h, pre)                                                       # model.py:1271, the last block's ffn pre-mix
        return rms_norm(x, self.w.out_norm(), cfg.eps), segs

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """ParallelHead (model.py:999-1019): float32 x @ W.T over the whole vocabulary."""
        return x.float() @ self.w.head().T

    def engram(self, li: int, W: dict, h: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
        """Engram.forward (model.py:350-365): the hash rows' embeddings, wkv (an FP8 GEMM), then the gated add."""
        cfg = self.cfg
        T = h.shape[0]
        e = self.w.engram_rows(li, rows.reshape(-1)).reshape(T, cfg.engram_cols * cfg.engram_dim)
        kv = self.g8(e) @ W["eg_wkv"].T
        key = kv[:, :cfg.hc * cfg.dim].reshape(T, cfg.hc, cfg.dim)
        value = kv[:, cfg.hc * cfg.dim:]
        return engram_gate(h, key, value, W["eg_qk"], cfg.eps)

    def block(self, li, W, h, pre, batch, segs, rts):
        """Block.forward (model.py:970-996): each sub-block's hc_mixes gives the pre-mix of the NEXT one (attention uses the previous
        block's ffn pre-mix, the FFN uses this attention's)."""
        cfg = self.cfg
        res = h
        a_pre, a_post, a_comb = hc_mixes(h, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"], cfg)
        x = rms_norm(hc_pre(h, pre), W["attn_norm"], cfg.eps)
        y = torch.empty_like(x)
        for (ids, start, st), (a, b), rt in zip(batch, segs, rts):
            y[a:b] = self.attention(li, W, x[a:b], start, st, rt)
        h = hc_post(y, res, a_post, a_comb)
        res = h
        f_pre, f_post, f_comb = hc_mixes(h, W["hc_ffn_fn"], W["hc_ffn_scale"], W["hc_ffn_base"], cfg)
        x = rms_norm(hc_pre(h, a_pre), W["ffn_norm"], cfg.eps)
        h = hc_post(self.moe(li, W, x), res, f_post, f_comb)
        return h, f_pre

    def attention(self, li, W, x, start, st: SeqState, rt: Runtime) -> torch.Tensor:
        """Attention.forward (model.py:766-791) for one sequence: x [T, dim] (the normed attention input)."""
        cfg = self.cfg
        T = x.shape[0]
        H, D, rd, win = cfg.n_heads, cfg.head_dim, cfg.rope_dim, cfg.window
        ratio = cfg.compress_ratios[li]
        pos = torch.arange(start, start + T)
        fc = rope_table(cfg, ratio > 0, pos)
        xg = self.g8(x)
        qr = rms_norm(xg @ W["wq_a"].T, W["q_norm"], cfg.eps)
        q = rope_tail((self.g8(qr) @ W["wq_b"].T).reshape(T, H, D), fc, rd)
        kv = rms_norm(xg @ W["wkv"].T, W["kv_norm"], cfg.eps)
        kv = self.e8(rope_tail(kv, fc, rd))                                       # _window_kv, model.py:706-708
        ring = st.window.setdefault(li, torch.zeros(win, D))
        if start == 0:
            keep = min(T, win)
            ring[pos[-keep:] % win] = kv[-keep:]                                  # slot = position % window (model.py:709-716)
            win_kv = kv
        else:
            ring[start % win] = kv[0]
            win_kv = ring
        all_kv, all_idx = win_kv, window_indices(win, T, start)
        if ratio:
            ckv, cidx = self.compressed_kv(li, W, x, qr, start, win_kv.shape[0], st, rt)
            all_kv = torch.cat([win_kv, ckv], 0)
            all_idx = torch.cat([all_idx.expand(T, -1), cidx.expand(T, -1)], -1)
        o = sparse_attn(q, all_kv, W["sink"], all_idx, D ** -0.5)
        o = rope_tail(o, fc, rd, inverse=True)                                   # model.py:782
        o = self.e8(o.reshape(T, cfg.o_groups, -1))                              # model.py:786-787
        o = torch.einsum("tgd,grd->tgr", o, W["wo_a"])                           # block-diagonal wo_a (bf16 in model.py: no GEMM rounding)
        return self.g8(o.flatten(1)) @ W["wo_b"].T

    def compress(self, li, W, x, start, st: SeqState):
        """Compressor.forward (model.py:458-485): the RoPE-free normed latents of the groups this call completes ([n, head_dim]) or None."""
        cfg = self.cfg
        ratio = cfg.compress_ratios[li]
        if ratio == 1:
            return rms_norm(x @ W["cmp_wkv"].T, W["cmp_norm"], cfg.eps)        # bf16 weight in model.py: no GEMM rounding
        D = cfg.head_dim
        kv, score = x.float() @ W["cmp_wkv"].T, x.float() @ W["cmp_wgate"].T     # float32 weights in model.py
        ks, ss = st.cmp_state.setdefault(li, (torch.zeros(ratio, D), torch.full((ratio, D), float("-inf"))))
        T = x.shape[0]
        if start == 0:
            rem = T % ratio
            cut = T - rem
            if rem:
                ks[:rem], ss[:rem] = kv[cut:], score[cut:]
            if T < ratio:
                return None
            pooled = (kv[:cut].reshape(-1, ratio, D) * score[:cut].reshape(-1, ratio, D).softmax(dim=1)).sum(dim=1)
        else:
            slot = start % ratio
            ks[slot], ss[slot] = kv[0], score[0]
            if (start + 1) % ratio:
                return None
            pooled = (ks * ss.softmax(dim=0)).sum(dim=0, keepdim=True)
        return rms_norm(pooled, W["cmp_norm"], cfg.eps)

    def group_positions(self, ratio: int, start: int, n: int) -> torch.Tensor:
        """A latent stands for the first token of its group (model.py:539-543, 753-758)."""
        if start == 0:
            return torch.arange(0, n * ratio, ratio)
        return torch.tensor([start + 1 - ratio])

    def compressed_kv(self, li, W, x, qr, start, offset, st: SeqState, rt: Runtime):
        """Attention._compress_kv (model.py:740-764): a kv source compresses (and its indexer, if any, reads the latent before RoPE);
        index sources select; the rest read their sources' cache and top-k."""
        cfg = self.cfg
        ratio = cfg.compress_ratios[li]
        T = x.shape[0]
        clen = (start + T) // ratio
        latent = None
        if li in cfg.kv_sources:
            latent = self.compress(li, W, x, start, st)
            rt.cmp_src = li
        if li in cfg.index_sources:
            if clen == 0:
                rt.topk = torch.empty(T, 0, dtype=torch.long)
            else:
                rt.topk = self.indexer(li, W, x, qr, latent, start, offset, st, rt)
        if latent is not None:
            gp = self.group_positions(ratio, start, latent.shape[0])
            lat = self.e4(rope_tail(latent, rope_table(cfg, True, gp), cfg.rope_dim), 16, True)
            st.cmp_kv[li].put(start // ratio, lat)
        if rt.cmp_src is None or rt.topk is None:
            raise RuntimeError(f"layer {li}: no compressed-KV or top-k source ran before it")
        return st.cmp_kv[rt.cmp_src].view(clen), rt.topk

    def indexer(self, li, W, x, qr, latent, start, offset, st: SeqState, rt: Runtime) -> torch.Tensor:
        """Indexer.forward (model.py:527-581): rows of the compressed KV each query attends to (shifted by offset), -1 = none."""
        cfg = self.cfg
        ratio = cfg.compress_ratios[li]
        T = x.shape[0]
        end = start + T
        IH, ID, rd = cfg.index_heads, cfg.index_dim, cfg.rope_dim
        if li in cfg.kv_sources:
            if latent is not None:
                gp = self.group_positions(ratio, start, latent.shape[0])
                k = rms_norm(latent @ W["ix_wk"].T, W["ix_k_norm"], cfg.eps)    # bf16 weight in model.py: no GEMM rounding
                k = self.e4(rope_tail(k, rope_table(cfg, True, gp), rd), 32, False)
                st.index_k[li].put(start // ratio, k)
            rt.index_src = li
        if rt.index_src is None:
            raise RuntimeError(f"layer {li}: no index-key source ran before it")
        q = (self.g8(qr) @ W["ix_wq_b"].T).reshape(T, IH, ID)
        q = self.e4(rope_tail(q, rope_table(cfg, True, torch.arange(start, end)), rd), 32, False)
        n = end // ratio
        ik = st.index_k[rt.index_src].view(n)
        w = (x @ W["ix_proj"].T) * (ID ** -0.5 * IH ** -0.5)                    # bf16 weight in model.py: no GEMM rounding
        score = torch.empty(T, n)
        step = max(1, (1 << 26) // max(1, IH * n))
        for a in range(0, T, step):
            b = min(T, a + step)
            score[a:b] = (torch.einsum("thd,nd->thn", q[a:b], ik).relu_() * w[a:b].unsqueeze(-1)).sum(dim=1)
        if start == 0:
            lens = (torch.arange(1, T + 1) // ratio).unsqueeze(-1)
            score.masked_fill_(torch.arange(n) >= lens, float("-inf"))
        else:
            lens = end // ratio
        if li == cfg.cand_source:
            rt.cand = select_candidate_blocks(score, lens, cfg.cand_blocks, cfg.cand_block)
        elif 0 <= cfg.cand_source < li:
            score = score.masked_fill(~rt.cand, float("-inf"))
        k = min(cfg.index_topk, n)
        idx = score.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idx < lens, idx + offset, -1)

    def moe(self, li, W, x) -> torch.Tensor:
        """MoE.forward (model.py:891-906): routed experts (FP4 in model.py, so FP8 inputs), the routing weight applied before w2, float32
        accumulation in expert order, plus the shared expert (FP8 in model.py), each with its own SwiGLU clamp."""
        cfg = self.cfg
        wts, idx = route(x, W["gate_w"], W["gate_b"], cfg)
        self.last_route = (idx, wts)
        xg = self.g8(x)
        y = torch.zeros(x.shape[0], cfg.dim)
        lim = cfg.swiglu_exp[li]
        experts = torch.unique(idx).tolist()
        for a in range(0, len(experts), self.expert_batch):
            chunk = experts[a:a + self.expert_batch]
            ws = self.w.experts(li, chunk)
            for e in chunk:
                w1, w2, w3 = ws[e]
                rows, slot = torch.where(idx == e)
                xs = xg[rows]
                hh = swiglu(xs @ w1.T, xs @ w3.T, lim) * wts[rows, slot, None]
                y.index_add_(0, rows, self.g8(hh) @ w2.T)
        hs = swiglu(xg @ W["sh_w1"].T, xg @ W["sh_w3"].T, cfg.swiglu_shexp[li])
        return y + self.g8(hs) @ W["sh_w2"].T


# ------------------------------------------------------------------------------------------------ CLI
def log_stderr(m: str):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", file=sys.stderr, flush=True)


def load_config(pack: GgufPack, orig_dir: Path | None, log) -> DsConfig:
    cfg = DsConfig.from_gguf(pack.kv, pack.vocab)
    if orig_dir is not None and (orig_dir / "config.json").exists():
        text = json.loads((orig_dir / "config.json").read_text()).get("text_config", {})
        diffs = cfg.check_against_hf(text)
        if diffs:
            raise ValueError("the pack's metadata and config.json disagree: " + "; ".join(diffs))
        log("geometry: pack metadata agrees with config.json")
    return cfg


def open_model(ns, log) -> tuple[DsModel, GgufPack]:
    pack = GgufPack(Path(ns.pack), Path(ns.engram) if ns.engram else None)
    log(f"pack {pack.dir.name}: {pack.missing()}")
    cfg = load_config(pack, Path(ns.orig) if ns.orig else None, log)
    threads = ns.threads or len(os.sched_getaffinity(0))
    torch.set_num_threads(threads)
    resident, weights, plan_path = None, getattr(ns, "weights", "pack"), getattr(ns, "resident", None)   # (tools that build their own ns)
    if weights == "device":
        if not plan_path:
            raise SystemExit("--weights device needs --resident PLAN.json (tt/tools/ds41_plan.py)")
        sys.path.insert(0, str(HERE.parent / "tools"))
        import ds41_plan  # noqa: E402
        plan = ds41_plan.read_plan(plan_path)
        if plan["n_layers"] != cfg.n_layers or plan["n_experts"] != cfg.n_experts:
            raise SystemExit(f"{plan_path}: a plan for {plan['n_layers']} x {plan['n_experts']}, the model is {cfg.n_layers} x {cfg.n_experts}")
        resident = [(li, e) for li, ex in enumerate(plan["layers"]) for e in ex]
    elif plan_path:
        raise SystemExit("--resident goes with --weights device")
    w = PackWeights(pack, cfg, int(ns.expert_cache_gb * 1e9), threads, log, ns.experts, weights, resident)
    log(f"routed experts: {ns.experts}; weights: {weights}" + (f" ({len(resident)} resident experts BFP4)" if resident else ""))
    return DsModel(cfg, w, ns.act_quant, ns.layers, log), pack


def tokenizer(ns):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(ns.tokenizer) if ns.tokenizer else Path(ns.orig) / "tokenizer.json"))


def chat_prompt(text: str, think: bool) -> str:
    """The GGUF's chat template (tokenizer.chat_template) rendered for one user message with add_generation_prompt: BOS, the thinking
    prefix (reasoning effort 75, the default) when thinking, <｜User｜>, the message, <｜Assistant｜> and <think> or </think>."""
    bos = "<｜begin▁of▁sentence｜>"
    if think:
        return (bos + "<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                + "<｜User｜>" + text + "<｜Assistant｜><think>")
    return bos + "<｜User｜>" + text + "<｜Assistant｜></think>"


def greedy(model, tok, ids: list, max_new: int, log) -> dict:
    """Greedy decoding from a fresh state: prefill `ids`, then one token a step until EOS or max_new tokens."""
    cfg = model.cfg
    st = model.new_state()
    t0 = time.monotonic()
    x, _ = model.forward([(ids, 0, st)])
    t_prefill = time.monotonic() - t0
    logits = model.logits(x[-1:])[0]
    out, steps = [], []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        out.append(nxt)
        log(f"token {len(out)}: {nxt} {tok.decode([nxt], skip_special_tokens=False)!r}")
        if nxt == cfg.eos or len(out) == max_new:
            break
        t1 = time.monotonic()
        x, _ = model.forward([([nxt], st.pos, st)])
        steps.append(time.monotonic() - t1)
        logits = model.logits(x)[0]
    return {"ids": out, "eos": bool(out) and out[-1] == cfg.eos, "prefill_s": round(t_prefill, 1),
            "decode_s_per_token": round(sum(steps) / len(steps), 2) if steps else None}


def prompt_ids(tok, cfg, text: str, chat: bool, think: bool, no_bos: bool = False) -> list:
    if chat or think:
        return tok.encode(chat_prompt(text, think), add_special_tokens=False).ids
    return ([] if no_bos else [cfg.bos]) + tok.encode(text, add_special_tokens=False).ids


def cmd_generate(ns, log) -> int:
    tok = tokenizer(ns)
    model, _pack = open_model(ns, log)
    ids = prompt_ids(tok, model.cfg, ns.prompt, ns.chat, ns.think, ns.no_bos)
    log(f"prompt: {len(ids)} tokens {ids[:32]}{' ...' if len(ids) > 32 else ''}; act_quant {model.act_quant}; layers {model.n_layers}")
    r = greedy(model, tok, ids, ns.max_new, log)
    print(tok.decode(r["ids"], skip_special_tokens=False))
    print(json.dumps({"prompt_ids": ids, "ids": r["ids"], "act_quant": model.act_quant, "experts": ns.experts, "weight_form": getattr(ns, "weights", "pack"), "resident": getattr(ns, "resident", None), "layers": model.n_layers,
                      "prefill_s": r["prefill_s"], "decode_s_per_token": r["decode_s_per_token"], "weights": model.w.stats},
                     separators=(",", ":")))
    return 0


def cmd_gsm8k(ns, log) -> int:
    """The first --n problems of the GSM8K test split, each as one chat turn (the question plus gsm8k.py's INSTRUCTION, the prompt the
    Qwen gates use), greedy; rows are appended to --out as they finish (name, gold, answer, correct, text, ids, timings)."""
    sys.path.insert(0, str(HERE))
    import gsm8k  # noqa: E402  (tt/ref/gsm8k.py: INSTRUCTION, gold, extract, correct; standard library only)
    tok = tokenizer(ns)
    model, _pack = open_model(ns, log)
    rows = [json.loads(x) for x in Path(ns.test).read_text().splitlines() if x.strip()][: ns.n]
    done = set()
    if Path(ns.out).exists():
        done = {json.loads(x)["name"] for x in Path(ns.out).read_text().splitlines() if x.strip()}
    n_ok = n_all = 0
    for i, r in enumerate(rows):
        name = f"gsm8k-{i:03d}"
        if name in done:
            continue
        ids = prompt_ids(tok, model.cfg, f"{r['question']}\n\n{gsm8k.INSTRUCTION}", True, ns.think)
        log(f"{name}: {len(ids)} prompt tokens")
        g = greedy(model, tok, ids, ns.max_new, log)
        text = tok.decode(g["ids"], skip_special_tokens=True)
        ref = gsm8k.gold(r["answer"])
        ok = gsm8k.correct(text, ref)
        n_ok += ok
        n_all += 1
        row = {"name": name, "gold": ref, "answer": gsm8k.extract(text), "correct": ok, "eos": g["eos"], "new_tokens": len(g["ids"]),
               "prefill_s": g["prefill_s"], "decode_s_per_token": g["decode_s_per_token"], "act_quant": model.act_quant, "experts": ns.experts, "weight_form": getattr(ns, "weights", "pack"), "resident": getattr(ns, "resident", None),
               "layers": model.n_layers, "text": text, "prompt_ids": ids, "ids": g["ids"]}
        with open(ns.out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        log(f"{name}: gold {ref} answer {row['answer']} {'OK' if ok else 'WRONG'} ({n_ok}/{n_all} this run)")
    print(json.dumps({"run": n_all, "correct": n_ok, "out": ns.out, "weights": model.w.stats}))
    return 0


def cmd_streams(ns, log) -> int:
    """Greedy streams for a prompt set (JSONL rows: name, text), one chat turn each (no thinking unless --think), --max-new tokens or
    EOS; rows (name, prompt_ids, ids, eos, text, timings) are appended to --out as each finishes; a rerun skips the names already there.
    `tt/ref/ds_compare.py` turns them into logits items and counts mismatches (Q-D D2-b)."""
    tok = tokenizer(ns)
    model, _pack = open_model(ns, log)
    rows = [json.loads(x) for x in Path(ns.prompts).read_text().splitlines() if x.strip()]
    done = set()
    if Path(ns.out).exists():
        done = {json.loads(x)["name"] for x in Path(ns.out).read_text().splitlines() if x.strip()}
    for r in rows:
        if r["name"] in done:
            continue
        ids = prompt_ids(tok, model.cfg, r["text"], True, ns.think)
        log(f"{r['name']}: {len(ids)} prompt tokens")
        g = greedy(model, tok, ids, ns.max_new, log)
        row = {"name": r["name"], "prompt_ids": ids, "ids": g["ids"], "eos": g["eos"], "act_quant": model.act_quant,
               "experts": ns.experts, "weight_form": getattr(ns, "weights", "pack"), "resident": getattr(ns, "resident", None), "layers": model.n_layers, "prefill_s": g["prefill_s"], "decode_s_per_token": g["decode_s_per_token"],
               "text": tok.decode(g["ids"], skip_special_tokens=False)}
        with open(ns.out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        log(f"{r['name']}: {len(g['ids'])} tokens, eos {g['eos']}")
    return 0


@dataclasses.dataclass
class Item:
    name: str
    ids: list


def load_items(path: str) -> list[Item]:
    """A JSON list of token ids, a JSON object with "ids", or JSONL rows with "ids" / "token_ids" (and "name" / "item_id")."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = None
    rows = [doc] if isinstance(doc, (list, dict)) else [json.loads(x) for x in text.splitlines() if x.strip()]
    items = []
    for r in rows:
        if isinstance(r, list):
            items.append(Item(f"item{len(items)}", [int(x) for x in r]))
        else:
            ids = r.get("ids", r.get("token_ids"))
            if ids is None:
                raise ValueError(f"{path}: a row has neither ids nor token_ids")
            items.append(Item(str(r.get("name", r.get("item_id", f"item{len(items)}"))), [int(x) for x in ids]))
    if not items or any(not i.ids for i in items):
        raise ValueError(f"{path}: no items, or an empty one")
    return items


def cmd_logits(ns, log) -> int:
    items = load_items(ns.ids)
    model, pack = open_model(ns, log)
    log(f"{len(items)} items, {sum(len(i.ids) for i in items)} tokens; act_quant {model.act_quant}; layers {model.n_layers}")
    dump = None
    routes: dict[int, np.ndarray] = {}
    if ns.dump:
        npos = ns.dump_positions
        dump = {"items": [i.name for i in items], "ids": [i.ids[:npos] for i in items], "positions": npos,
                "act_quant": model.act_quant, "layers_run": model.n_layers, "hidden": {}, "routing": {}}

        def after(li, h, segs):                                                # h enters layer li + 1 (li = -1: the embedding, expanded)
            dump["hidden"][li] = [h[a:min(b, a + npos)].clone() for a, b in segs]
            if li >= 0 and model.last_route is not None:
                idx, wts = model.last_route
                dump["routing"][li] = [(idx[a:min(b, a + npos)].clone(), wts[a:min(b, a + npos)].clone()) for a, b in segs]
    else:
        after = None
    if ns.routes:
        inner = after

        def after(li, h, segs):                                                # noqa: F811  (every position's routed experts, D2-e)
            if inner is not None:
                inner(li, h, segs)
            if li >= 0 and model.last_route is not None:
                routes[li] = model.last_route[0].to(torch.int16).numpy().copy()
    states = [model.new_state() for _ in items]
    t0 = time.monotonic()
    x, segs = model.forward([(it.ids, 0, st) for it, st in zip(items, states)], after_layer=after)
    t_fwd = time.monotonic() - t0
    n_rows = 0
    with open(ns.out, "w") as f:
        for it, (a, b) in zip(items, segs):
            for c in range(a, b, 256):
                lg = model.logits(x[c:min(b, c + 256)])
                lp = torch.log_softmax(lg, dim=-1)
                vals, idx = lp.topk(ns.topk, dim=-1)
                for r in range(lg.shape[0]):
                    q = c - a + r
                    tgt = it.ids[q + 1] if q + 1 < len(it.ids) else None
                    f.write(json.dumps({"item": it.name, "pos": q, "target": tgt,
                                        "target_logp": None if tgt is None else round(float(lp[r, tgt]), 6),
                                        "top": [[int(i), round(float(v), 6)] for i, v in zip(idx[r].tolist(), vals[r].tolist())]},
                                       separators=(",", ":")) + "\n")
                    n_rows += 1
            if dump is not None:
                dump.setdefault("final", []).append(x[a:min(b, a + ns.dump_positions)].clone())
    if dump is not None:
        torch.save(dump, ns.dump)
    if ns.routes:
        np.savez_compressed(ns.routes, items=np.array([i.name for i in items]), segs=np.array(segs, dtype=np.int64),
                            **{f"layer_{li:02d}": r for li, r in sorted(routes.items())})
    meta = {"tool": "tt/ref/ds_ref.py", "pack": pack.dir.name, "shards": pack.shards, "engram": pack.engram_file,
            "act_quant": model.act_quant, "experts": ns.experts, "weight_form": getattr(ns, "weights", "pack"), "resident": getattr(ns, "resident", None), "layers": model.n_layers, "items": len(items), "positions": n_rows,
            "forward_s": round(t_fwd, 1), "torch": torch.__version__, "threads": torch.get_num_threads(), "weights": model.w.stats}
    Path(ns.out + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


def summary(t: torch.Tensor) -> dict:
    t = t.float()
    return {"shape": list(t.shape), "finite": bool(torch.isfinite(t).all()), "mean_abs": float(t.abs().mean()),
            "std": float(t.std()), "max_abs": float(t.abs().max())}


def cmd_check(ns, log) -> int:
    """Real-data smoke: one expert of each expert type and one dense tensor of each dense type the present files hold, dequantized and
    summarised (shape, finite, scale); the Engram hash tables against the geometry; a few Engram rows when the table is present."""
    pack = GgufPack(Path(ns.pack), Path(ns.engram) if ns.engram else None)
    cfg = load_config(pack, Path(ns.orig) if ns.orig else None, log)
    shapes = expected_shapes(cfg)
    res = {"pack": pack.dir.name, "present": pack.missing(), "shards": pack.shards, "experts": {}, "dense": {}, "problems": []}
    seen_e, seen_d = set(), set()
    role_of = {v: k for k, v in EXPERT_TENSORS.items()}
    key_of = {v: k for k, v in LAYER_TENSORS.items()}
    for k, alts in LAYER_TENSOR_ALIASES.items():
        for v in alts:
            key_of[v] = k
    key_of["engram_gate.weight"] = "eg_qk"
    for name, (_p, _h, t) in sorted(pack.where.items()):
        tn = t["type_name"]
        part = name.split(".", 2)[2] if name.startswith("blk.") else name
        if part in role_of:
            if tn in seen_e:
                continue
            seen_e.add(tn)
            for e in (0, cfg.n_experts - 1):
                t0 = time.monotonic()
                w = pack.read_slab(name, e)
                s = summary(w) | {"seconds": round(time.monotonic() - t0, 2)}
                ok = s["finite"] and list(w.shape) == shapes[role_of[part]] and 1e-4 < s["std"] < 1.0
                res["experts"][f"{name}[{e}] {tn}"] = s
                if not ok:
                    res["problems"].append(f"{name}[{e}]: {s}")
                log(f"{name} expert {e} ({tn}): {s}")
        elif tn not in seen_d and tn not in ("I32", "I64") and "engram_embd" not in name and name != "per_layer_token_embd.weight":
            seen_d.add(tn)
            w = pack.read(name)
            s = summary(w)
            k = key_of.get(part)
            want = shapes.get(k) if k else {"token_embd.weight": [cfg.vocab, cfg.dim], "output.weight": [cfg.vocab, cfg.dim],
                                             "output_norm.weight": [cfg.dim]}.get(name)
            shape_ok = want is None or list(w.shape) == want or (
                k == "wo_a" and list(w.shape) == [cfg.o_groups * cfg.o_lora, cfg.n_heads * cfg.head_dim // cfg.o_groups]
            )
            ok = s["finite"] and shape_ok and s["max_abs"] > 0
            res["dense"][f"{name} {tn}"] = s | {"expected_shape": want}
            if not ok:
                res["problems"].append(f"{name}: {s} (expected {want})")
            log(f"{name} ({tn}): {s}")
    if pack.has_engram_tables():
        tabs = pack.engram_tables(cfg)
        hs = EngramHasher(tabs["engram_token_map.weight"], tabs["engram_multipliers.weight"],
                          tabs["engram_primes.weight"], tabs["engram_offsets.weight"],
                          cfg.engram_ngram, cfg.engram_heads, cfg.engram_pad_id)
        try:
            check_engram_params(hs, cfg)
            res["engram_tables"] = "primes and offsets agree with the geometry"
        except ValueError as e:
            res["problems"].append(str(e))
        res["engram_token_map"] = {"max": int(hs.tm.max()), "min": int(hs.tm.min()), "pad": hs.pad}
        res["engram_multipliers_odd"] = bool((hs.mult % 2 == 1).all())
        for li in cfg.engram_layers:
            name = f"blk.{li}.engram_embd.weight"
            if pack.has(name) or pack.has("per_layer_token_embd.weight"):
                sample = [cfg.bos % cfg.vocab, 100 % cfg.vocab, 200 % cfg.vocab, 300 % cfg.vocab]
                rows = hs.ids(sample, 0, 4)[:, cfg.engram_layers.index(li)].reshape(-1)
                e = pack.read_engram_rows(cfg, li, rows)
                res["dense"][f"{name} rows"] = summary(e)
    res["ok"] = not res["problems"]
    text = json.dumps(res, indent=1)
    print(text)
    if ns.out:
        Path(ns.out).write_text(text)
    return 0 if res["ok"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--pack", default=str(PACK_DIR), help="the pack's folder (default <data>/packs/ista-dsv41-flash-1017-gsq-rco)")
    p.add_argument("--engram", help=f"the Engram table's GGUF (default: {ENGRAM_FILE} in --pack)")
    p.add_argument("--orig", default=str(ORIG_DIR), help="DeepSeek's config.json / tokenizer.json folder (the geometry is checked against it)")
    p.add_argument("--tokenizer", help="tokenizer.json (default: --orig's)")
    p.add_argument("--act-quant", default="model", choices=ACT_QUANT_MODES,
                   help="model: every FP8/FP4 activation rounding of model.py; explicit: only its explicit act_quant calls; off: none")
    p.add_argument("--layers", type=int, help="run only the first N layers (plumbing smoke tests), then the final norm and head")
    p.add_argument("--experts", default="pack", choices=EXPERT_FORMS,
                   help="pack: the pack's values; bfp4: rounded by tt-lab's BFP4 packer (bfp_round.py: requant.cpp's, 3 magnitude bits, one "
                        "exponent per 16 input values of an output row: the device layout of routed experts)")
    p.add_argument("--weights", default="pack", choices=WEIGHT_FORMS,
                   help="pack: the pack's values; device: the Q-D engine's weights (D3): quantized matrices as tt-lab's BFP8 qstrips, "
                        "F32 / BF16 tensors as they are, the --resident experts BFP4 and every other expert the pack's values")
    p.add_argument("--resident", help="with --weights device: the resident plan JSON (tt/tools/ds41_plan.py)")
    p.add_argument("--expert-cache-gb", type=float, default=40.0, help="LRU cache of dequantized routed experts (float32), GB")
    p.add_argument("--threads", type=int, help="torch and dequant threads (default: the CPUs this process may use)")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="greedy generation")
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-new", type=int, default=32)
    g.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template (one user turn, no thinking)")
    g.add_argument("--think", action="store_true", help="the chat template with thinking on")
    g.add_argument("--no-bos", action="store_true", help="raw prompt without BOS (default: BOS first, as the chat template does)")
    lg = sub.add_parser("logits", help="teacher-forced top-k log-probs per position")
    lg.add_argument("--ids", required=True, help="JSON list of ids, or JSONL rows with ids / token_ids (and name)")
    lg.add_argument("--out", required=True, help="JSONL: item, pos, target, target_logp, top [[id, logp], ...]")
    lg.add_argument("--topk", type=int, default=20)
    lg.add_argument("--dump", help=".pt: per-layer residual streams (and routing) of the first --dump-positions positions")
    lg.add_argument("--dump-positions", type=int, default=4)
    lg.add_argument("--routes", help=".npz: the routed expert ids of every position, one [positions, topk] int16 array a layer "
                                     "(layer_00 ..), with items and segs (Q-D D2-e)")
    c = sub.add_parser("check", help="real-data smoke: dequantize one expert and one dense tensor of each type")
    c.add_argument("--out", help="also write the JSON summary here")
    sm = sub.add_parser("streams", help="greedy streams for a prompt set (JSONL: name, text), chat form")
    sm.add_argument("--prompts", required=True)
    sm.add_argument("--max-new", type=int, default=96)
    sm.add_argument("--think", action="store_true")
    sm.add_argument("--out", required=True, help="JSONL, appended; names already in it are skipped")
    q = sub.add_parser("gsm8k", help="greedy answers to the first N GSM8K test problems, scored with tt/ref/gsm8k.py")
    q.add_argument("--test", required=True, help="the GSM8K test split (test.jsonl: question, answer)")
    q.add_argument("--n", type=int, default=10)
    q.add_argument("--max-new", type=int, default=512)
    q.add_argument("--think", action="store_true", help="the chat template with thinking on (default: no thinking)")
    q.add_argument("--out", required=True, help="JSONL, appended; problems already in it are skipped (a stopped run resumes)")
    ns = p.parse_args(argv)
    if ns.engram is None and (Path(ns.pack) / ENGRAM_FILE).exists():
        ns.engram = str(Path(ns.pack) / ENGRAM_FILE)
    return {"generate": cmd_generate, "logits": cmd_logits, "check": cmd_check, "gsm8k": cmd_gsm8k, "streams": cmd_streams}[ns.cmd](ns, log_stderr)


if __name__ == "__main__":
    sys.exit(main())
